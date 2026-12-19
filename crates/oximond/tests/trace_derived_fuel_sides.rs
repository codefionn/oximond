//! The fuel a fast loop derives from its scaled induction instead of carrying
//! it, when a side trace hangs on the guard the loop closes on and no side
//! comes back to the loop.
//!
//! A folded `while` or `repeat` loop whose tree has no side that rejoins has
//! no fuel parameter in its header. Its exits compute the fuel left from the
//! integer copy of the induction: `start fuel - (copy now - copy at entry) /
//! (16 * step)`. A side on the fold guard takes that value as its own fuel
//! and reports it when it leaves.
//!
//! The shape needs a loop around the `while` loop (the loop-bound guard gets
//! a side only then) and a side that ends at a `return` that cannot run on
//! into a caller: the function is called through `pcall` or resumed as a
//! coroutine, and the outer loop makes one trip or returns from inside.
//!
//! Lua code cannot read the fuel, so the results alone would not show a
//! wrong one. The count of native loop-backs does: a run reports
//! `start fuel - fuel left` as its iterations. The same program compiled
//! without range proofs carries its fuel through the header and counts one
//! unit per loop-back, so the two counts are equal exactly when the derived
//! fuel is right at every exit.

use oximond::runtime::Value;
use oximond::{CompatibilityProfile, ExecutionMode, Lua, TracingOptFlags};

const ALL: [CompatibilityProfile; 6] = [
    CompatibilityProfile::Lua51,
    CompatibilityProfile::Lua52,
    CompatibilityProfile::Lua53,
    CompatibilityProfile::Lua54,
    CompatibilityProfile::Lua55,
    CompatibilityProfile::LuaJit21,
];

fn outcome(
    profile: CompatibilityProfile,
    mode: ExecutionMode,
    flags: TracingOptFlags,
    source: &str,
) -> (Result<Vec<Value>, String>, Lua) {
    let mut lua = Lua::builder()
        .profile(profile)
        .execution_mode(mode)
        .tracing_opt_flags(flags)
        .build()
        .unwrap();
    lua.vm_mut().use_synchronous_jit_compilation();
    let results = lua.exec(source).map_err(|error| format!("{error:?}"));
    (results, lua)
}

/// Runs `source` under every profile in the interpreter, in tracing mode and
/// in tracing mode without range proofs. The three results agree, the
/// tracing run entered native code (and installed a side when `sides` is
/// set), and it counts as many native loop-backs as the run whose loops carry
/// their fuel.
fn assert_fuel_agrees(source: &str, sides: bool) {
    let fast = TracingOptFlags::default();
    let carried = fast.without(TracingOptFlags::RANGE_PROOFS);
    for profile in ALL {
        let (expected, _) = outcome(profile, ExecutionMode::Interpreter, fast, source);
        let (derived, derived_lua) = outcome(profile, ExecutionMode::Tracing, fast, source);
        let (plain, plain_lua) = outcome(profile, ExecutionMode::Tracing, carried, source);
        assert!(expected.is_ok(), "{profile:?} {source}: {expected:?}");
        assert_eq!(
            format!("{derived:?}"),
            format!("{expected:?}"),
            "{profile:?} {source}"
        );
        assert_eq!(
            format!("{plain:?}"),
            format!("{expected:?}"),
            "{profile:?} without range proofs {source}"
        );
        let derived = derived_lua.vm().jit_statistics().trace;
        let plain = plain_lua.vm().jit_statistics().trace;
        assert!(
            derived.native_entries > 0 && (!sides || derived.side_installs > 0),
            "{profile:?} {source} {derived:?}"
        );
        assert_eq!(
            derived.iterations, plain.iterations,
            "{profile:?} {source}: native loop-backs with derived fuel and with carried fuel"
        );
    }
}

/// The program around a function `g(n, start, m)`: the tables it reads and a
/// driver that calls it 400 times with varying bounds.
fn program(function: &str, driver: &str) -> String {
    format!(
        r"
        local t, tb = {{}}, {{}}
        for i = 1, 6100 do t[i] = i % 17 + 1; tb[i] = i % 17 + 1 end
        for i = 30, 6100, 37 do tb[i] = false end
        {function}
        {driver}
        "
    )
}

/// Calls `g` through `pcall`, which no side returns through.
const PCALL: &str = r"
        local total = 0
        for k = 1, 400 do
            local ok, v = pcall(g, 60 + k % 60, 1 + k % 3, 5 + k % 30)
            total = (total + (ok and v or -1)) % 1000003
        end
        return total
";

/// Calls `g` in a coroutine that yields each result.
const COROUTINE: &str = r"
        local total = 0
        local co = coroutine.wrap(function()
            local k = 0
            while true do
                k = k + 1
                coroutine.yield(g(60 + k % 60, 1 + k % 3, 5 + k % 30))
            end
        end)
        for k = 1, 400 do total = (total + co()) % 1000003 end
        return total
";

/// Calls `g` through `pcall` with garbage made before each call, so entries
/// run on the small budget of a pending collection, and with loops longer
/// than that budget: the fast loop leaves by its poll exit and comes back.
const PCALL_SHORT_FUEL: &str = r#"
        local total, junk = 0, {}
        for k = 1, 260 do
            for j = 1, 40 do junk[j] = {k, j, tostring(k * j)} end
            local n = (k % 7 == 0) and 9 or (k % 5 == 0) and 6000 or 700 + (k * 37) % 5000
            local ok, v = pcall(g, n, 1 + k % 3, 5 + k % 300)
            total = (total + (ok and v or -1)) % 1000003
        end
        return total
"#;

#[test]
fn a_side_on_the_fold_guard_takes_fuel_divided_by_an_odd_step() {
    // Step 3: the exits divide the distance by 48 (`SDiv` by a constant).
    for driver in [PCALL, COROUTINE] {
        assert_fuel_agrees(
            &program(
                r"
        local function g(n, start, m)
            local s = 0
            for o = 1, 1 do
                local i = start
                while i <= n do s = s + t[i]; i = i + 3 end
                s = s + 1
            end
            return s
        end",
                driver,
            ),
            true,
        );
    }
}

#[test]
fn a_side_on_the_fold_guard_takes_fuel_shifted_by_a_power_of_two_step() {
    for step in [1, 2, 4] {
        assert_fuel_agrees(
            &program(
                &format!(
                    r"
        local function g(n, start, m)
            local s = 0
            local go = true
            while go do
                local i = start
                while i <= n do s = s + t[i]; i = i + {step} end
                go = false
            end
            return s
        end"
                ),
                PCALL,
            ),
            true,
        );
    }
}

#[test]
fn a_side_on_the_fold_guard_of_a_downward_loop_takes_its_fuel() {
    for step in [1, 2, 3] {
        assert_fuel_agrees(
            &program(
                &format!(
                    r"
        local function g(n, start, m)
            local s = 0
            for o = 1, 3 do
                local i = n
                while i >= start do s = s + t[i]; i = i - {step} end
                if o == 1 then return s end
            end
            return s
        end"
                ),
                COROUTINE,
            ),
            true,
        );
    }
}

#[test]
fn a_side_on_the_fold_guard_of_a_loop_that_tests_last_takes_its_fuel() {
    // `repeat` tests the next value: the side gets the fuel the iteration
    // began with.
    for step in [1, 3] {
        assert_fuel_agrees(
            &program(
                &format!(
                    r"
        local function g(n, start, m)
            local s = 0
            for o = 1, 2 do
                local i = start
                repeat s = s + t[i]; i = i + {step} until i > n
                s = s + o
            end
            return s
        end"
                ),
                PCALL,
            ),
            true,
        );
    }
}

#[test]
fn a_side_on_the_fold_guard_of_a_float_loop_takes_its_fuel() {
    // A float induction: the fuel comes from its integer copy. The loop
    // after the outer one is where the side ends.
    assert_fuel_agrees(
        &program(
            r"
        local function g(n, start, m)
            local s = 0
            for o = 1, 1 do
                local i = start + 0.0
                while i <= n do s = s + t[i]; i = i + 3.0 end
            end
            local q = 0
            for k = 1, m do q = q + t[k] end
            return s + q
        end",
            PCALL,
        ),
        true,
    );
}

#[test]
fn derived_fuel_that_runs_out_before_the_side_is_taken_agrees() {
    // An integer loop this long gets no side on its bound (it would not
    // pay), a float loop does.
    for step in [1, 3, 7] {
        assert_fuel_agrees(
            &program(
                &format!(
                    r"
        local function g(n, start, m)
            local s = 0
            for o = 1, 1 do
                local i = start
                while i <= n do s = s + t[i]; i = i + {step} end
                s = s + 1
            end
            return s
        end"
                ),
                PCALL_SHORT_FUEL,
            ),
            false,
        );
    }
}

#[test]
fn a_body_exit_of_a_loop_with_derived_fuel_reports_its_fuel() {
    // The `break` leaves from the body, in the first iteration for some
    // starts (a distance of zero under the division).
    for step in [2, 3] {
        assert_fuel_agrees(
            &program(
                &format!(
                    r"
        local function g(n, start, m)
            local s = 0
            for o = 1, 1 do
                local i = start
                while i <= n do
                    if tb[i] == false then break end
                    s = s + tb[i]
                    i = i + {step}
                end
                s = s + 1
            end
            return s
        end"
                ),
                PCALL,
            ),
            true,
        );
    }
}

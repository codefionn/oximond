//! Keyless range plans around their size limit, against the interpreter.
//!
//! A loop with no array access the range plan could prove still gets a fast
//! version when its tree is small (`KEYLESS_MAX_TREE`, 12 instructions): the
//! induction runs as a scaled integer copy, the bound test and the fuel test
//! fold into one compare, and a float induction the body does not read is
//! rebuilt at the exits only. One instruction more and the loop keeps its
//! guarded form.
//!
//! Each test takes one loop form and grows its body a statement at a time, so
//! the tree crosses the limit inside the sweep: with these bodies the plans
//! were seen at every size from 5 to 12 and at none from 13 up. The driver
//! then changes what the loop is given after it is compiled: float bounds for
//! integer ones, fractional bounds, a fractional step, empty and negative
//! ranges, bounds near 2^40 (the largest the integer copy takes) and past it,
//! and a start of `-0.0`. The results carry the type and all 17 digits of
//! every value, so a float that came back as an integer or a lost sign of
//! zero shows.

use oximond::{CompatibilityProfile, ExecutionMode, Lua};

const ALL: [CompatibilityProfile; 6] = [
    CompatibilityProfile::Lua51,
    CompatibilityProfile::Lua52,
    CompatibilityProfile::Lua53,
    CompatibilityProfile::Lua54,
    CompatibilityProfile::Lua55,
    CompatibilityProfile::LuaJit21,
];

/// Calls `run(lo, hi, st, cut)` with integer arguments until its loop is
/// compiled, then with the arguments described in the module's comment, and
/// returns a hash of everything `run` returned with a few samples.
const DRIVER: &str = r##"
        local function show(...)
            local out = {}
            for k = 1, select("#", ...) do
                local v = select(k, ...)
                out[k] = (math.type and math.type(v) or type(v)) .. ":" .. string.format("%.17g", v)
            end
            return table.concat(out, " ")
        end
        local acc = {}
        local function note(...) acc[#acc + 1] = show(...) end
        for r = 1, 100 do note(run(1 + r % 5, 20 + r % 37, 1 + r % 2, 25)) end
        for r = 1, 24 do note(run(1 + r % 5, 20.0 + r % 37, 1, 25)) end
        for r = 1, 24 do note(run(1.0 + r % 5, 20 + r % 37, 1, 25)) end
        for r = 1, 24 do note(run(1.5 + r % 5, 20.25 + r % 37, 2, 25)) end
        for r = 1, 24 do note(run(1 + r % 5, 20 + r % 37, 0.5, 25.0)) end
        for r = 1, 20 do note(run(10 + r % 3, 9 + r % 3, 1, 9)) end
        for r = 1, 20 do note(run(-20 - r % 9, -3 + r % 5, 1, -7)) end
        for r = 1, 16 do note(run(2^40 - 5 + r % 3, 2^40 + 9, 1, 0)) end
        for r = 1, 16 do note(run(2^50 - 40, 2^50 - 30 + r % 3, 2, 0)) end
        for r = 1, 16 do note(run(-0.0, 6 + r % 3, 1, 3)) end
        for r = 1, 16 do note(run(7 * (r % 2), 12, 1, 9)) end
        for r = 1, 40 do note(run(1 + r % 5, 20 + r % 37, 1 + r % 2, 4)) end
        local h = 0
        for k = 1, #acc do
            local line = acc[k]
            for c = 1, #line do h = (h * 31 + string.byte(line, c)) % 2147483647 end
        end
        return #acc, h, acc[1], acc[101], acc[125], acc[149], acc[173], acc[197], acc[237], acc[#acc]
"##;

fn outcome(profile: CompatibilityProfile, mode: ExecutionMode, source: &str) -> (String, u64) {
    let mut lua = Lua::builder()
        .profile(profile)
        .execution_mode(mode)
        .build()
        .unwrap();
    lua.vm_mut().use_synchronous_jit_compilation();
    let results = lua.exec(source).map_err(|error| format!("{error:?}"));
    assert!(
        results.is_ok(),
        "{profile:?} {mode:?} {source}: {results:?}"
    );
    let entries = lua.vm().jit_statistics().trace.native_entries;
    (format!("{results:?}"), entries)
}

/// Runs the loop `form` with 0 to 8 extra statements in its body (`{extra}`
/// in `form`) under every profile, in the interpreter and in tracing mode.
fn sweep(form: &str) {
    for extra in 0..=8 {
        let statements: Vec<String> = (0..extra)
            .map(|at| format!("a{0} = a{0} + i; ", at % 4))
            .collect();
        let body = form.replace("{extra}", &statements.concat());
        let source = format!(
            r"
        local function run(lo, hi, st, cut)
            local s, last = 0, 0
            local a0, a1, a2, a3 = 1, 2, 3, 4
            {body}
            return s, last, a0, a1, a2, a3
        end
        {DRIVER}"
        );
        for profile in ALL {
            let (expected, _) = outcome(profile, ExecutionMode::Interpreter, &source);
            let (actual, entries) = outcome(profile, ExecutionMode::Tracing, &source);
            assert_eq!(actual, expected, "{profile:?} {source}");
            assert!(entries > 0, "{profile:?} never ran natively: {source}");
        }
    }
}

#[test]
fn integer_for_loops_agree_across_the_keyless_limit() {
    sweep("for i = lo, hi, 1 do s = s + i; {extra}end");
    sweep("for i = hi, lo, -1 do s = s + i; {extra}end");
    sweep("for i = lo, hi, 3 do s = s + i; {extra}end");
}

#[test]
fn float_for_loops_agree_across_the_keyless_limit() {
    sweep("for i = lo + 0.0, hi, 1.0 do s = s + i; {extra}end");
    sweep("for i = lo, hi, 0.5 do s = s + i; {extra}end");
    sweep("for i = hi, lo, -0.25 do s = s + i; {extra}end");
}

#[test]
fn for_loops_with_a_step_from_a_variable_agree_across_the_keyless_limit() {
    sweep("for i = lo, hi, st do s = s + i; {extra}end");
}

#[test]
fn integer_while_loops_agree_across_the_keyless_limit() {
    sweep(
        "local i = lo
            while i <= hi do s = s + i; {extra}i = i + 1 end
            last = i",
    );
    sweep(
        "local i = lo
            while i < hi do s = s + i; {extra}i = i + 2 end
            last = i",
    );
    sweep(
        "local i = hi
            while i >= lo do s = s + i; {extra}i = i - 3 end
            last = i",
    );
}

#[test]
fn float_while_loops_agree_across_the_keyless_limit() {
    sweep(
        "local i = lo + 0.0
            while i <= hi do s = s + 1 / (i + 0.5); {extra}i = i + 1.0 end
            last = i",
    );
    sweep(
        "local i = lo
            while i <= hi do s = s + i; {extra}i = i + 0.5 end
            last = i",
    );
    sweep(
        "local i = hi
            while i > lo do s = s + i; {extra}i = i - 0.75 end
            last = i",
    );
}

#[test]
fn loops_that_test_last_or_break_agree_across_the_keyless_limit() {
    sweep(
        "local i = lo
            repeat s = s + i; {extra}i = i + 1 until i > hi
            last = i",
    );
    sweep(
        "local i = lo
            while i <= hi do
                if i == cut then break end
                s = s + i; {extra}i = i + 1
            end
            last = i",
    );
}

#[test]
fn a_float_loop_from_negative_zero_agrees_across_the_keyless_limit() {
    // `1 / i` is `-inf` in the first iteration of a run that starts at
    // `-0.0`: the integer copy has no sign of zero to give back.
    sweep(
        "local i = (lo % 7 == 0) and -0.0 or 0.0
            while i <= hi % 50 do s = s + 1 / i; {extra}i = i + 1.0 end
            last = i",
    );
}

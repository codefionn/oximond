//! Array keys of the form `x % K + c` in the fast loop, against the
//! interpreter.
//!
//! The fast version of a loop reads and writes `t[x % K + c]` with no bounds
//! compare when its entry proved the table long enough. Where `x` is an
//! upward integer induction that starts at zero or above, the entry asks for
//! the slots the run can reach (`min(K - 1, max(start, bound)) + c`) and
//! not for all `K + c - 1`, so a loop of 500 trips over a table of 500 slots
//! keeps its fast version under `% 1000`. Other keys ask for `K + c - 1`.
//!
//! Each test compiles one loop on a table longer than `K`, then runs it on
//! tables shorter than `K`, as long as `K` and one longer, with ranges that
//! end inside the table, on its last slot and past it, start below zero,
//! start past the table, and are empty. A key the proof let through
//! unchecked would read or write past the array. Only the profiles with
//! integer modulo (5.3 and later) take the unchecked path, the others run
//! the same loops with checked keys.

use oximond::{CompatibilityProfile, ExecutionMode, Lua};

const ALL: [CompatibilityProfile; 6] = [
    CompatibilityProfile::Lua51,
    CompatibilityProfile::Lua52,
    CompatibilityProfile::Lua53,
    CompatibilityProfile::Lua54,
    CompatibilityProfile::Lua55,
    CompatibilityProfile::LuaJit21,
];

/// Calls `run(t, a, lo, hi)` on a long table until its loop is compiled,
/// then on tables of 15 lengths with 8 kinds of range each, and returns a
/// hash of the results and of what the tables hold afterwards.
const DRIVER: &str = r##"
        local function make(n)
            local t = {}
            for i = 1, n do t[i] = (i * 7) % 23 end
            return t
        end
        local a = make(4400)
        local sizes = {500, 1000, 1001, 2000, 8, 9, 64, 66, 300, 499, 600, 16, 17, 3, 1}
        local out = 0
        local function sig(t, n)
            local h = #t
            for k = 1, n do
                local v = rawget(t, k)
                h = (h * 31 + (v or -1)) % 1000003
            end
            return h
        end
        local long = make(2000)
        for r = 1, 120 do
            out = (out * 31 + run(long, a, r % 5, 300 + r % 90)) % 1000003
        end
        for which = 1, #sizes do
            local n = sizes[which]
            for r = 1, 24 do
                local t = make(n)
                local lo, hi
                local m = r % 8
                if m == 0 then lo, hi = 0, n - 1
                elseif m == 1 then lo, hi = 0, n + 5
                elseif m == 2 then lo, hi = -9, n - 2
                elseif m == 3 then lo, hi = n + 3, n + 40
                elseif m == 4 then lo, hi = 2, 1
                elseif m == 5 then lo, hi = n - 1, n - 1
                elseif m == 6 then lo, hi = 0, 1999
                else lo, hi = -2000, -1990 end
                local ok, v = pcall(run, t, a, lo, hi)
                out = (out * 31 + (ok and v or 99) + sig(t, n + 8)) % 1000003
            end
        end
        return out
"##;

fn outcome(profile: CompatibilityProfile, mode: ExecutionMode, source: &str) -> (String, u64) {
    let mut lua = Lua::builder()
        .profile(profile)
        .execution_mode(mode)
        .build()
        .unwrap();
    lua.vm_mut().use_synchronous_jit_compilation();
    let results = lua.exec(source).map_err(|error| format!("{error:?}"));
    assert!(results.is_ok(), "{profile:?} {mode:?}: {results:?}");
    let entries = lua.vm().jit_statistics().trace.native_entries;
    (format!("{results:?}"), entries)
}

/// Runs the loop `body` of `run(t, a, lo, hi)` under every profile, in the
/// interpreter and in tracing mode.
fn agrees(body: &str) {
    let source = format!("local function run(t, a, lo, hi)\n{body}\n        end\n{DRIVER}");
    for profile in ALL {
        let (expected, _) = outcome(profile, ExecutionMode::Interpreter, &source);
        let (traced, entries) = outcome(profile, ExecutionMode::Tracing, &source);
        assert_eq!(traced, expected, "{profile:?}\n{body}");
        assert!(entries > 0, "{profile:?} ran no native code\n{body}");
    }
}

#[test]
fn a_load_in_a_for_loop_shorter_than_the_modulus() {
    agrees(
        r"
            local s = 0
            for i = lo, hi do s = s + (t[i % 1000 + 1] or -7) + a[i + 2001] end
            return s",
    );
}

#[test]
fn a_load_under_a_small_modulus() {
    agrees(
        r"
            local s = 0
            for i = lo, hi do s = s + (t[i % 8 + 1] or -7) + a[i + 2001] end
            return s",
    );
}

#[test]
fn a_load_with_an_offset_above_one() {
    agrees(
        r"
            local s = 0
            for i = lo, hi do s = s + (t[i % 64 + 3] or -7) + a[i + 2001] end
            return s",
    );
}

#[test]
fn a_store_in_a_for_loop_shorter_than_the_modulus() {
    agrees(
        r"
            local s = 0
            for i = lo, hi do t[i % 1000 + 1] = a[i + 2001] + 1; s = s + a[i + 2001] end
            return s",
    );
}

#[test]
fn a_store_of_the_index_with_an_offset_of_two() {
    agrees(
        r"
            local s = 0
            for i = lo, hi do t[i % 16 + 2] = i; s = s + a[i + 2001] end
            return s",
    );
}

#[test]
fn a_load_in_a_for_loop_that_steps_by_three() {
    agrees(
        r"
            local s = 0
            for i = lo, hi, 3 do s = s + (t[i % 500 + 1] or -7) + a[i + 2001] end
            return s",
    );
}

#[test]
fn a_load_in_a_for_loop_that_counts_down() {
    agrees(
        r"
            local s = 0
            for i = hi, lo, -1 do s = s + (t[i % 1000 + 1] or -7) + a[i + 2001] end
            return s",
    );
}

#[test]
fn a_load_in_a_while_loop_that_tests_first() {
    agrees(
        r"
            local s, i = 0, lo
            while i <= hi do s = s + (t[i % 1000 + 1] or -7) + a[i + 2001]; i = i + 1 end
            return s",
    );
}

#[test]
fn a_load_in_a_while_loop_that_steps_by_two() {
    agrees(
        r"
            local s, i = 0, lo
            while i < hi do s = s + (t[i % 300 + 1] or -7) + a[i + 2001]; i = i + 2 end
            return s",
    );
}

#[test]
fn a_load_in_a_repeat_loop_that_tests_last() {
    agrees(
        r"
            local s, i = 0, lo
            repeat s = s + (t[i % 1000 + 1] or -7) + a[i + 2001]; i = i + 1 until i > hi
            return s",
    );
}

#[test]
fn a_load_before_the_break_that_ends_the_loop() {
    agrees(
        r"
            local s, i = 0, lo
            while true do
            s = s + (t[i % 1000 + 1] or -7) + a[i + 2001]
            if i >= hi then break end
            i = i + 1
            end
            return s",
    );
}

#[test]
fn a_load_that_a_branch_reads() {
    agrees(
        r"
            local s = 0
            for i = lo, hi do
            local v = t[i % 1000 + 1] or -7
            if v % 3 == 0 then s = s + v * 2 else s = s - v end
            s = s + a[i + 2001]
            end
            return s",
    );
}

#[test]
fn two_keys_of_one_table_under_two_moduli() {
    agrees(
        r"
            local s = 0
            for i = lo, hi do s = s + (t[i % 1000 + 1] or -7) + (t[i % 7 + 2] or -3) + a[i + 2001] end
            return s",
    );
}

#[test]
fn a_key_whose_dividend_is_not_the_induction() {
    agrees(
        r"
            local s, h = 0, 17
            for i = lo, hi do h = (h * 31 + i) % 4096; s = s + (t[h % 600 + 1] or -7) + a[i + 2001] end
            return s",
    );
}

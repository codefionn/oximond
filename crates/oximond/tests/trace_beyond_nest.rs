//! An outer side trace that runs past the loops around its root: through a
//! short loop beside them, unrolled, to the function's return, where it
//! leaves for the interpreter. The results are the interpreter's in every
//! profile, including when the short loop changes length or the function
//! returns values.

use oximond::runtime::Value;
use oximond::{CompatibilityProfile, ExecutionMode, Lua};

const PROFILES: [CompatibilityProfile; 6] = [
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
    source: &str,
) -> (Result<Vec<Value>, String>, Lua) {
    let mut lua = Lua::builder()
        .profile(profile)
        .execution_mode(mode)
        .build()
        .unwrap();
    lua.vm_mut().use_synchronous_jit_compilation();
    let results = lua.exec(source).map_err(|error| format!("{error:?}"));
    (results, lua)
}

/// Runs `source` traced and interpreted in every profile and checks that the
/// outcomes agree. In Lua 5.1, whose loops are float loops a tree carries
/// (integer loops in later profiles may not repay their outer sides), the
/// tree must also have taken a side past its nest, a side of a side.
fn assert_beyond(source: &str) {
    for profile in PROFILES {
        let (expected, _) = outcome(profile, ExecutionMode::Interpreter, source);
        let (actual, lua) = outcome(profile, ExecutionMode::Tracing, source);
        assert_eq!(actual, expected, "{profile:?} {source}");
        assert!(expected.is_ok(), "{profile:?} {expected:?}");
        let stats = lua.vm().jit_statistics().trace;
        assert!(stats.native_entries > 0, "{profile:?} {stats:?}");
        if profile == CompatibilityProfile::Lua51 {
            assert!(stats.side_installs >= 2, "{profile:?} {stats:?}");
        }
    }
}

#[test]
fn a_nest_and_the_short_loop_after_it_run_to_the_return() {
    assert_beyond(
        "local items = {}
         for i = 1, 6 do items[i] = {x = i, v = i * 0.5} end
         local function step(dt)
             for i = 1, #items do
                 local a = items[i]
                 for j = i + 1, #items do
                     local b = items[j]
                     a.v = a.v + (b.x - a.x) * dt
                 end
             end
             for i = 1, #items do
                 local a = items[i]
                 a.x = a.x + a.v * dt
             end
         end
         for _ = 1, 12000 do step(0.001) end
         local total = 0
         for i = 1, #items do total = total + items[i].x + items[i].v end
         return math.floor(total * 1000)",
    );
}

#[test]
fn the_short_loop_changing_length_leaves_at_its_step() {
    assert_beyond(
        "local items = {}
         for i = 1, 6 do items[i] = {x = i, v = i * 0.5} end
         local function step(dt, n)
             for i = 1, #items do
                 local a = items[i]
                 for j = i + 1, #items do
                     local b = items[j]
                     a.v = a.v + (b.x - a.x) * dt
                 end
             end
             local moved = 0
             for i = 1, n do
                 local a = items[i]
                 a.x = a.x + a.v * dt
                 moved = moved + 1
             end
             return moved
         end
         local count = 0
         for round = 1, 12000 do
             count = count + step(0.001, round % 997 == 0 and 4 or 6)
         end
         local total = 0
         for i = 1, #items do total = total + items[i].x + items[i].v end
         return math.floor(total * 1000), count",
    );
}

/// The trace statistics of `source` traced in `profile`, after checking the
/// outcome against the interpreter's.
fn traced(profile: CompatibilityProfile, source: &str) -> oximond::vm::TraceStatistics {
    let (expected, _) = outcome(profile, ExecutionMode::Interpreter, source);
    let (actual, lua) = outcome(profile, ExecutionMode::Tracing, source);
    assert_eq!(actual, expected, "{profile:?} {source}");
    assert!(expected.is_ok(), "{profile:?} {expected:?}");
    lua.vm().jit_statistics().trace
}

/// A nest whose inner loop leaves through a side on most outer trips (the
/// `break` below) and through its own closing branch on the others. The
/// outer side that leaves by the closing branch of the side's copy of the
/// loop is then a side of a side, and the loop after the nest is reached
/// from its guard at the outer loop's latch. That guard's side has to end in
/// front of the loop, which only the scout behind an outer side arranges: an
/// ordinary side recording aborts at the loop every time and leaves the exit
/// to the interpreter, twice a call.
const NEST_LEFT_THROUGH_A_SIDE: &str = "
    local items = {}
    for i = 1, 6 do items[i] = {x = i, v = i * 0.5, n = (i % 3 == 0) and 28 or 40} end
    local tail = {}
    for i = 1, 150 do tail[i] = i * 0.25 end
    local function step(dt)
        for i = 1, #items do
            local a = items[i]
            for j = 1, a.n do
                if j % 8 == 5 then
                    a.v = a.v + dt
                    if j > 30 then break end
                else
                    a.v = a.v + j * dt * 0.001
                end
            end
        end
        BEYOND
    end
    for _ = 1, CALLS do step(0.001) end
    local total = 0
    for i = 1, #items do total = total + items[i].x + items[i].v end
    return math.floor(total * 1000)";

/// Checks that `beyond`, the code after the nest of
/// [`NEST_LEFT_THROUGH_A_SIDE`], runs in native code in every profile: the
/// tree is entered far less often than the function is called.
fn assert_descendant_beyond(beyond: &str) {
    const CALLS: u64 = 2000;
    let source = NEST_LEFT_THROUGH_A_SIDE
        .replace("BEYOND", beyond)
        .replace("CALLS", &CALLS.to_string());
    for profile in PROFILES {
        let stats = traced(profile, &source);
        assert!(
            stats.native_entries > 0 && stats.native_entries * 4 < CALLS,
            "{profile:?}: {} native entries in {CALLS} calls, {stats:?}",
            stats.native_entries
        );
    }
}

#[test]
fn a_long_loop_after_a_nest_left_through_a_side_of_a_side_runs_native() {
    assert_descendant_beyond(
        "local sum = 0
         for i = 1, #tail do sum = sum + tail[i] * dt end
         items[1].x = items[1].x + sum",
    );
}

#[test]
fn a_while_loop_after_a_nest_left_through_a_side_of_a_side_runs_native() {
    assert_descendant_beyond(
        "local i = 1
         while i <= #items do
             local a = items[i]
             a.x = a.x + a.v * dt
             i = i + 1
         end
         return i",
    );
}

/// The plain nest of `algorithm/nbody`: the side that returns into the
/// caller and comes round to the nest again is a side of the loop side after
/// the nest. Its guards sit at the same instructions as the outer side's,
/// but the run never fails them there, so a scout behind it would record
/// the code after the nest a second time, as sides nothing enters. The tree
/// keeps the four sides the run takes.
#[test]
fn the_side_that_returns_to_the_caller_gets_no_second_copy_of_the_code_after_the_nest() {
    let source = "local items = {}
         for i = 1, 6 do items[i] = {x = i, v = i * 0.5} end
         local function step(dt)
             for i = 1, #items do
                 local a = items[i]
                 for j = i + 1, #items do
                     local b = items[j]
                     a.v = a.v + (b.x - a.x) * dt
                 end
             end
             for i = 1, #items do
                 local a = items[i]
                 a.x = a.x + a.v * dt
             end
         end
         for _ = 1, 12000 do step(0.001) end
         local total = 0
         for i = 1, #items do total = total + items[i].x + items[i].v end
         return math.floor(total * 1000)";
    let stats = traced(CompatibilityProfile::Lua51, source);
    assert_eq!((stats.side_installs, stats.loop_sides), (4, 1), "{stats:?}");
    assert!(stats.native_entries < 100, "{stats:?}");
}

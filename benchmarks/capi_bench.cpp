extern "C" {
#include "lua.h"
#include "lauxlib.h"
void luaL_openlibs(lua_State *L);
#ifdef OXIMOND_CAPI
lua_State *oximond_newstate_with_options(lua_Alloc allocator, void *data,
                                         int profile, int execution);
#endif
}

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

int c_add(lua_State *L)
{
    double a = lua_tonumber(L, 1);
    double b = lua_tonumber(L, 2);
    lua_pushnumber(L, a + b);
    return 1;
}

int c_add_write_unrelated(lua_State *L)
{
    double a = lua_tonumber(L, 1);
    double b = lua_tonumber(L, 2);
    double s = a + b;
    lua_pushnumber(L, s);
    lua_setfield(L, lua_upvalueindex(1), "last");
    lua_pushnumber(L, s);
    return 1;
}

int c_bounce(lua_State *L)
{
    // arg 1 = Lua fn, arg 2 = number
    lua_pushvalue(L, 1);
    lua_pushvalue(L, 2);
    lua_call(L, 1, 1);
    return 1;
}

lua_State *open_state(bool tracing)
{
#ifdef OXIMOND_CAPI
    lua_State *L = oximond_newstate_with_options(nullptr, nullptr, 21, tracing ? 1 : 0);
    if (!L) {
        std::fprintf(stderr, "oximond_newstate_with_options failed\n");
        std::exit(1);
    }
    luaL_openlibs(L);
    return L;
#else
    lua_State *L = luaL_newstate();
    if (!L) {
        std::fprintf(stderr, "luaL_newstate failed\n");
        std::exit(1);
    }
    luaL_openlibs(L);
    if (!tracing) {
        if (luaL_dostring(L, "if jit then jit.off() end") != 0) {
            std::fprintf(stderr, "jit.off failed: %s\n", lua_tostring(L, -1));
            std::exit(1);
        }
    }
    return L;
#endif
}

void exec_or_die(lua_State *L, const char *code)
{
    if (luaL_loadstring(L, code) != 0 || lua_pcall(L, 0, 1, 0) != 0) {
        std::fprintf(stderr, "lua error: %s\n", lua_tostring(L, -1));
        std::exit(1);
    }
}

void run_lua_to_c_interp(long n)
{
    lua_State *L = open_state(false);
    lua_pushcfunction(L, c_add);
    lua_setglobal(L, "cadd");
    lua_pushnumber(L, static_cast<double>(n));
    lua_setglobal(L, "N");
    exec_or_die(L,
        "local f = cadd\n"
        "local s = 0\n"
        "for i = 1, N do\n"
        "  s = s + f(i, 3)\n"
        "end\n"
        "return s\n");
    std::printf("%.1f\n", lua_tonumber(L, -1));
    lua_close(L);
}

void run_lua_to_c_trace(long n)
{
    lua_State *L = open_state(true);
    lua_pushcfunction(L, c_add);
    lua_setglobal(L, "cadd");
    lua_pushnumber(L, static_cast<double>(n));
    lua_setglobal(L, "N");
    // >= 20 guest ops per iteration so the loop compiles with vmcall.
    exec_or_die(L,
        "local f = cadd\n"
        "local s, acc, cnt = 0, 0.0, 0\n"
        "for i = 1, N do\n"
        "  local x = i % 80\n"
        "  local y = ((i - x) / 80) % 80\n"
        "  local z = (i - x) / 6400\n"
        "  local fx = x * 0.13 + y * 0.07\n"
        "  local fy = y * 0.11 - z * 0.05\n"
        "  local h = f(x, z)\n"
        "  local d = fx * fy + h * 0.5\n"
        "  if d > 10.0 then cnt = cnt + 1 end\n"
        "  acc = acc + d\n"
        "  s = s + x + y\n"
        "end\n"
        "return s + acc + cnt\n");
    std::printf("%.2f\n", lua_tonumber(L, -1));
    lua_close(L);
}

void run_lua_to_c_trace_tables(long n, bool write_unrelated)
{
    lua_State *L = open_state(true);
    if (write_unrelated) {
        lua_newtable(L);
        lua_pushnumber(L, 0.0);
        lua_setfield(L, -2, "last");
        lua_pushcclosure(L, c_add_write_unrelated, 1);
    } else {
        lua_pushcfunction(L, c_add);
    }
    lua_setglobal(L, "cadd");
    lua_pushnumber(L, static_cast<double>(n));
    lua_setglobal(L, "N");
    // 16 record tables in an array + 2 bound config tables + array read across a host call.
    exec_or_die(L,
        "local f = cadd\n"
        "local recs = {}\n"
        "for k = 1, 16 do\n"
        "  recs[k] = { x = k * 1.5, y = k * 0.5, z = k * 0.25, w = k + 1.0, a = 1.0, b = 2.0 }\n"
        "end\n"
        "local cfg = { scale = 0.5, bias = 1.25, limit = 12.0, weight = 0.75 }\n"
        "local arr = {}\n"
        "for k = 1, 64 do arr[k] = k * 0.125 end\n"
        "local acc, cnt = 0.0, 0\n"
        "for i = 1, N do\n"
        "  local idx = (i - 1) % 16 + 1\n"
        "  local r = recs[idx]\n"
        "  local aidx = (i - 1) % 64 + 1\n"
        "  local av = arr[aidx]\n"
        "  local px = r.x * cfg.scale + r.y * cfg.weight\n"
        "  local py = r.z + r.w * cfg.bias + av\n"
        "  local h = f(px, py)\n"
        "  local d = h + r.a * cfg.scale + r.b * cfg.weight + arr[aidx]\n"
        "  if d > cfg.limit then cnt = cnt + 1 end\n"
        "  acc = acc + d\n"
        "end\n"
        "return acc + cnt\n");
    std::printf("%.2f\n", lua_tonumber(L, -1));
    lua_close(L);
}

void run_c_to_lua(long n, bool use_pcall)
{
    lua_State *L = open_state(false);
    exec_or_die(L, "return function(a, b) return a + b end");
    // stack[1] is the Lua function
    double sum = 0.0;
    for (long i = 1; i <= n; ++i) {
        lua_pushvalue(L, 1);
        lua_pushnumber(L, static_cast<double>(i));
        lua_pushnumber(L, 3.0);
        if (use_pcall) {
            if (lua_pcall(L, 2, 1, 0) != 0) {
                std::fprintf(stderr, "pcall error: %s\n", lua_tostring(L, -1));
                std::exit(1);
            }
        } else {
            lua_call(L, 2, 1);
        }
        sum += lua_tonumber(L, -1);
        lua_pop(L, 1);
    }
    std::printf("%.1f\n", sum);
    lua_close(L);
}

void run_c_to_c(long n)
{
    lua_State *L = open_state(false);
    lua_pushcfunction(L, c_add);
    double sum = 0.0;
    for (long i = 1; i <= n; ++i) {
        lua_pushvalue(L, 1);
        lua_pushnumber(L, static_cast<double>(i));
        lua_pushnumber(L, 3.0);
        if (lua_pcall(L, 2, 1, 0) != 0) {
            std::fprintf(stderr, "pcall error: %s\n", lua_tostring(L, -1));
            std::exit(1);
        }
        sum += lua_tonumber(L, -1);
        lua_pop(L, 1);
    }
    std::printf("%.1f\n", sum);
    lua_close(L);
}

void run_lua_c_lua(long n)
{
    lua_State *L = open_state(false);
    lua_pushcfunction(L, c_bounce);
    lua_setglobal(L, "bounce");
    lua_pushnumber(L, static_cast<double>(n));
    lua_setglobal(L, "N");
    exec_or_die(L,
        "local b = bounce\n"
        "local function inc(x) return x + 1 end\n"
        "local s = 0\n"
        "for i = 1, N do\n"
        "  s = s + b(inc, i)\n"
        "end\n"
        "return s\n");
    std::printf("%.1f\n", lua_tonumber(L, -1));
    lua_close(L);
}

void run_capi_rawgeti_seti(long n)
{
    lua_State *L = open_state(false);
    const int size = 1024;
    lua_createtable(L, size, 0);
    for (int k = 1; k <= size; ++k) {
        lua_pushinteger(L, k);
        lua_rawseti(L, 1, k);
    }
    long long sum = 0;
    for (long i = 0; i < n; ++i) {
        int idx = static_cast<int>(i & (size - 1)) + 1;
        lua_rawgeti(L, 1, idx);
        lua_Integer v = lua_tointeger(L, -1);
        lua_pop(L, 1);
        sum += v;
        lua_pushinteger(L, v + 1);
        lua_rawseti(L, 1, idx);
    }
    std::printf("%lld\n", sum);
    lua_close(L);
}

void run_capi_fields(long n)
{
    lua_State *L = open_state(false);
    lua_newtable(L);
    lua_pushnumber(L, 1.0);
    lua_setfield(L, 1, "x");
    lua_pushnumber(L, 2.0);
    lua_setfield(L, 1, "y");
    double sum = 0.0;
    for (long i = 0; i < n; ++i) {
        lua_getfield(L, 1, "x");
        double x = lua_tonumber(L, -1);
        lua_pop(L, 1);
        lua_getfield(L, 1, "y");
        double y = lua_tonumber(L, -1);
        lua_pop(L, 1);
        sum += x + y;
        lua_pushnumber(L, x + 0.5);
        lua_setfield(L, 1, "x");
    }
    std::printf("%.1f\n", sum);
    lua_close(L);
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <case> <iterations>\n", argv[0]);
        return 2;
    }
    const char *name = argv[1];
    long n = std::atol(argv[2]);
    if (std::strcmp(name, "lua_to_c_interp") == 0) {
        run_lua_to_c_interp(n);
    } else if (std::strcmp(name, "lua_to_c_trace") == 0) {
        run_lua_to_c_trace(n);
    } else if (std::strcmp(name, "lua_to_c_trace_tables") == 0) {
        run_lua_to_c_trace_tables(n, false);
    } else if (std::strcmp(name, "lua_to_c_trace_unrelated_write") == 0) {
        run_lua_to_c_trace_tables(n, true);
    } else if (std::strcmp(name, "c_to_lua_pcall") == 0) {
        run_c_to_lua(n, true);
    } else if (std::strcmp(name, "c_to_lua_call") == 0) {
        run_c_to_lua(n, false);
    } else if (std::strcmp(name, "c_to_c_pcall") == 0) {
        run_c_to_c(n);
    } else if (std::strcmp(name, "lua_c_lua") == 0) {
        run_lua_c_lua(n);
    } else if (std::strcmp(name, "capi_rawgeti_seti") == 0) {
        run_capi_rawgeti_seti(n);
    } else if (std::strcmp(name, "capi_fields") == 0) {
        run_capi_fields(n);
    } else {
        std::fprintf(stderr, "unknown case: %s\n", name);
        return 2;
    }
    return 0;
}

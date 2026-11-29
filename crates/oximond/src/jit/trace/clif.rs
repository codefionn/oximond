//! The Cranelift calls whose shape differs between the two releases the trace
//! compiler builds against. The `cranelift-0.138` feature (the default) takes
//! the newer release, `cranelift-0.130` the older one. `emit.rs` is written
//! against 0.138; this module gives 0.130 the same names.
//!
//! What 0.138 changed:
//!
//! - `MemFlags` became an index into the function's flag set, and the flags
//!   themselves moved to `MemFlagsData`, which the instruction builders take
//!   by value. In 0.130 `MemFlags` holds the flags, so it stands in for
//!   `MemFlagsData`. The `with_*` setters gained a `bool`; [`readonly`]
//!   covers the one `emit.rs` uses.
//! - The `*_imm` builders are deprecated in favour of `*_imm_s`, which
//!   sign-extends the immediate as `*_imm` did, and `*_imm_u`. The
//!   [`InstBuilderImmS`] trait adds the `_s` names to 0.130.
//! - `stack_load` and `stack_store` take the pointer type, and
//!   `FunctionBuilder::finalize` the target's frontend config.

use cranelift_codegen::ir::{InstBuilder, StackSlot, Type, Value};
use cranelift_codegen::isa::TargetFrontendConfig;
use cranelift_frontend::FunctionBuilder;

#[cfg(not(feature = "cranelift-0.138"))]
pub(super) use cranelift_codegen::ir::MemFlags as MemFlagsData;
#[cfg(feature = "cranelift-0.138")]
pub(super) use cranelift_codegen::ir::MemFlagsData;

/// `flags` with the readonly bit set.
#[cfg(feature = "cranelift-0.138")]
pub(super) const fn readonly(flags: MemFlagsData) -> MemFlagsData {
    flags.with_readonly(true)
}

/// `flags` with the readonly bit set.
#[cfg(not(feature = "cranelift-0.138"))]
pub(super) const fn readonly(flags: MemFlagsData) -> MemFlagsData {
    flags.with_readonly()
}

/// Loads a `ty` from `slot` at `offset`; `pointer` is the address type.
pub(super) fn stack_load(
    builder: &mut FunctionBuilder<'_>,
    pointer: Type,
    ty: Type,
    slot: StackSlot,
    offset: i32,
) -> Value {
    #[cfg(feature = "cranelift-0.138")]
    return builder.ins().stack_load(pointer, ty, slot, offset);
    #[cfg(not(feature = "cranelift-0.138"))]
    {
        let _ = pointer;
        builder.ins().stack_load(ty, slot, offset)
    }
}

/// Stores `value` to `slot` at `offset`; `pointer` is the address type.
pub(super) fn stack_store(
    builder: &mut FunctionBuilder<'_>,
    pointer: Type,
    value: Value,
    slot: StackSlot,
    offset: i32,
) {
    #[cfg(feature = "cranelift-0.138")]
    builder.ins().stack_store(pointer, value, slot, offset);
    #[cfg(not(feature = "cranelift-0.138"))]
    {
        let _ = pointer;
        builder.ins().stack_store(value, slot, offset);
    }
}

/// Ends the function `builder` translates. 0.130 ignores `config`.
pub(super) fn finalize(builder: FunctionBuilder<'_>, config: TargetFrontendConfig) {
    #[cfg(feature = "cranelift-0.138")]
    builder.finalize(config);
    #[cfg(not(feature = "cranelift-0.138"))]
    {
        let _ = config;
        builder.finalize();
    }
}

#[cfg(not(feature = "cranelift-0.138"))]
mod imm_s {
    use cranelift_codegen::ir::condcodes::IntCC;
    use cranelift_codegen::ir::immediates::Imm64;
    use cranelift_codegen::ir::{InstBuilder, Value};

    macro_rules! imm_s {
        ($($name:ident => $old:ident),* $(,)?) => {
            $(
                #[doc = concat!("`", stringify!($old), "`, which sign-extends its immediate.")]
                fn $name<T: Into<Imm64>>(self, x: Value, y: T) -> Value {
                    self.$old(x, y)
                }
            )*
        };
    }

    /// The 0.138 names of the `*_imm` builders `emit.rs` uses.
    pub(in crate::jit::trace) trait InstBuilderImmS<'f>:
        InstBuilder<'f>
    {
        imm_s! {
            band_imm_s => band_imm,
            bxor_imm_s => bxor_imm,
            iadd_imm_s => iadd_imm,
            imul_imm_s => imul_imm,
            ishl_imm_s => ishl_imm,
            sdiv_imm_s => sdiv_imm,
            srem_imm_s => srem_imm,
            sshr_imm_s => sshr_imm,
            ushr_imm_s => ushr_imm,
        }

        /// `icmp_imm`, which sign-extends its immediate.
        fn icmp_imm_s<T: Into<Imm64>>(self, cond: IntCC, x: Value, y: T) -> Value {
            self.icmp_imm(cond, x, y)
        }
    }

    impl<'f, B: InstBuilder<'f>> InstBuilderImmS<'f> for B {}
}

#[cfg(not(feature = "cranelift-0.138"))]
pub(super) use imm_s::InstBuilderImmS;

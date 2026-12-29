//! Direct machine code for the common 64-bit instructions, on values in registers.
//!
//! What has no form here goes through the encoder that works on stack slots, with the values
//! it reads put in their slots before and its result taken back after.

use std::collections::HashMap;

use lamina_mir::{
    AddressMode, FloatBinOp, FloatCmpOp, FloatUnOp, Immediate, Instruction, IntBinOp, IntCmpOp,
    MirType, Operand, Register, ScalarType, VirtualReg,
};

use super::x86_64::EXIT_LABEL;
use super::x86_64_homes::{Bits, Home, Homes};

const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBP: u8 = 5;

/// Where an operand is.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Place {
    Gp(u8),
    Xmm(u8),
    Slot(i32),
    Is(i64),
}

/// The operand of an instruction that takes a register or memory.
#[derive(Clone, Copy)]
enum Rm {
    Reg(u8),
    Mem(u8, i32),
}

/// What comes after an instruction.
pub(super) struct Ahead<'a> {
    pub following: Option<&'a Instruction>,
    /// What is live after `following`, when it is a branch.
    pub after_following: Option<&'a Bits>,
    /// The block laid out behind this one.
    pub next_block: Option<&'a str>,
    /// The epilogue is right behind the instruction.
    pub at_the_end: bool,
}

pub(super) struct Direct<'a> {
    pub homes: &'a Homes,
    pub slots: &'a HashMap<VirtualReg, i32>,
    pub returns: Option<&'a MirType>,
    pub code: Vec<u8>,
    pub fixups: Vec<(usize, String)>,
}

const I64: MirType = MirType::Scalar(ScalarType::I64);
const PTR: MirType = MirType::Scalar(ScalarType::Ptr);
const F64: MirType = MirType::Scalar(ScalarType::F64);

fn is_word(ty: &MirType) -> bool {
    *ty == I64 || *ty == PTR
}

impl Direct<'_> {
    // ---- Bytes ----

    /// One instruction: prefix, REX, opcode, ModRM and what follows from it. `bytes` is for an
    /// 8-bit register, which needs a REX to be one of the newer ones.
    fn emit(&mut self, prefix: u8, wide: bool, bytes: bool, opcode: &[u8], reg: u8, rm: Rm) {
        if prefix != 0 {
            self.code.push(prefix);
        }
        let base = match rm {
            Rm::Reg(base) | Rm::Mem(base, _) => base,
        };
        let rex = u8::from(wide) << 3 | (reg >> 3) << 2 | base >> 3;
        if rex != 0 || bytes {
            self.code.push(0x40 | rex);
        }
        self.code.extend_from_slice(opcode);
        let reg = (reg & 7) << 3;
        match rm {
            Rm::Reg(base) => self.code.push(0xC0 | reg | base & 7),
            Rm::Mem(base, offset) => {
                let short = i8::try_from(offset);
                let mode = match short {
                    Ok(0) if base & 7 != RBP => 0x00,
                    Ok(_) => 0x40,
                    Err(_) => 0x80,
                };
                self.code.push(mode | reg | base & 7);
                if base & 7 == 4 {
                    self.code.push(0x24);
                }
                match short {
                    Ok(_) if mode == 0 => {}
                    Ok(short) => self.code.push(short as u8),
                    Err(_) => self.code.extend_from_slice(&offset.to_le_bytes()),
                }
            }
        }
    }

    fn number(&mut self, register: u8, value: i64) {
        if let Ok(value) = u32::try_from(value) {
            if register >= 8 {
                self.code.push(0x41);
            }
            self.code.push(0xB8 | register & 7);
            self.code.extend_from_slice(&value.to_le_bytes());
        } else if let Ok(value) = i32::try_from(value) {
            self.emit(0, true, false, &[0xC7], 0, Rm::Reg(register));
            self.code.extend_from_slice(&value.to_le_bytes());
        } else {
            self.code.push(0x48 | register >> 3);
            self.code.push(0xB8 | register & 7);
            self.code.extend_from_slice(&value.to_le_bytes());
        }
    }

    /// Moves 64 bits; no flags change. Goes through rax when neither side is a register.
    fn copy(&mut self, to: Place, from: Place) {
        if to == from {
            return;
        }
        match (to, from) {
            (Place::Gp(to), Place::Gp(from)) => {
                self.emit(0, true, false, &[0x8B], to, Rm::Reg(from))
            }
            (Place::Gp(to), Place::Slot(at)) => {
                self.emit(0, true, false, &[0x8B], to, Rm::Mem(RBP, at))
            }
            (Place::Gp(to), Place::Xmm(from)) => {
                self.emit(0x66, true, false, &[0x0F, 0x7E], from, Rm::Reg(to))
            }
            (Place::Gp(to), Place::Is(value)) => self.number(to, value),
            (Place::Xmm(to), Place::Gp(from)) => {
                self.emit(0x66, true, false, &[0x0F, 0x6E], to, Rm::Reg(from))
            }
            (Place::Xmm(to), Place::Xmm(from)) => {
                self.emit(0, false, false, &[0x0F, 0x28], to, Rm::Reg(from))
            }
            (Place::Xmm(to), Place::Slot(at)) => {
                self.emit(0xF3, false, false, &[0x0F, 0x7E], to, Rm::Mem(RBP, at))
            }
            (Place::Xmm(to), Place::Is(0)) => {
                self.emit(0, false, false, &[0x0F, 0x57], to, Rm::Reg(to))
            }
            (Place::Slot(at), Place::Gp(from)) => {
                self.emit(0, true, false, &[0x89], from, Rm::Mem(RBP, at))
            }
            (Place::Slot(at), Place::Xmm(from)) => {
                self.emit(0x66, false, false, &[0x0F, 0xD6], from, Rm::Mem(RBP, at))
            }
            (to, from) => {
                self.copy(Place::Gp(RAX), from);
                self.copy(to, Place::Gp(RAX));
            }
        }
    }

    // ---- Places ----

    fn slot(&self, vreg: &VirtualReg) -> Option<Place> {
        self.slots.get(vreg).map(|at| Place::Slot(*at))
    }

    fn register(&self, reg: &Register) -> Option<Place> {
        let Register::Virtual(vreg) = reg else {
            return None;
        };
        match self.homes.of(vreg) {
            Some(Home::Gp(home)) => Some(Place::Gp(home)),
            Some(Home::Xmm(home)) => Some(Place::Xmm(home)),
            None => self.slot(vreg),
        }
    }

    fn operand(&self, operand: &Operand) -> Option<Place> {
        match operand {
            Operand::Register(reg) => self.register(reg),
            Operand::Immediate(Immediate::I64(value)) => Some(Place::Is(*value)),
            Operand::Immediate(Immediate::F64(value)) => Some(Place::Is(value.to_bits() as i64)),
            Operand::Immediate(_) => None,
        }
    }

    /// An integer operand and where it is, unless it is kept with the doubles.
    fn whole(&self, operand: &Operand) -> Option<Place> {
        self.operand(operand)
            .filter(|place| !matches!(place, Place::Xmm(_)))
    }

    /// The register to work out a result in: its home, unless `other` is still read there.
    fn worked_in(to: Place, other: Place) -> u8 {
        match to {
            Place::Gp(home) if other != to => home,
            _ => RAX,
        }
    }

    /// The place as an operand, in `spare` when it is a number.
    fn rm(&mut self, place: Place, spare: u8) -> Rm {
        match place {
            Place::Gp(register) => Rm::Reg(register),
            Place::Slot(at) => Rm::Mem(RBP, at),
            place => {
                self.copy(Place::Gp(spare), place);
                Rm::Reg(spare)
            }
        }
    }

    /// The place as an operand of a double instruction, in xmm`spare` when it is not one.
    fn double_rm(&mut self, place: Place, spare: u8) -> Rm {
        match place {
            Place::Xmm(register) => Rm::Reg(register),
            Place::Slot(at) => Rm::Mem(RBP, at),
            place => {
                self.copy(Place::Xmm(spare), place);
                Rm::Reg(spare)
            }
        }
    }

    // ---- Instructions ----

    /// Loads the values of a function's parameters from their slots.
    pub fn begin(&mut self, params: impl Iterator<Item = VirtualReg>) {
        for vreg in params {
            self.take_back(&vreg);
        }
    }

    fn take_back(&mut self, vreg: &VirtualReg) {
        let reg = Register::Virtual(*vreg);
        if let (Some(home), Some(slot)) = (self.register(&reg), self.slot(vreg)) {
            self.copy(home, slot);
        }
    }

    fn put_away(&mut self, vreg: &VirtualReg) {
        let reg = Register::Virtual(*vreg);
        if let (Some(home), Some(slot)) = (self.register(&reg), self.slot(vreg)) {
            self.copy(slot, home);
        }
    }

    /// Puts what a general instruction reads, and what it would overwrite, in the slots. Gives
    /// what to take back after it.
    pub fn before_general(&mut self, inst: &Instruction, after: Option<&Bits>) -> Vec<VirtualReg> {
        let mut away = Vec::new();
        for reg in inst.use_regs() {
            if let Register::Virtual(vreg) = reg
                && self.homes.of(vreg).is_some()
                && !away.contains(vreg)
            {
                self.put_away(vreg);
                away.push(*vreg);
            }
        }
        let mut back = Vec::new();
        if inst.is_terminator() {
            return back;
        }
        let defined = match inst.def_reg() {
            Some(Register::Virtual(vreg)) => Some(*vreg),
            _ => None,
        };
        for (vreg, home) in after
            .into_iter()
            .flat_map(|live| self.homes.with_homes(live))
        {
            if Some(vreg) != defined && overwrites(inst, home) {
                if !away.contains(&vreg) {
                    self.put_away(&vreg);
                }
                back.push(vreg);
            }
        }
        back.extend(defined.filter(|vreg| self.homes.of(vreg).is_some()));
        back
    }

    pub fn after_general(&mut self, back: &[VirtualReg]) {
        for vreg in back {
            self.take_back(vreg);
        }
    }

    /// Encodes the instruction, and maybe the one after it with it. Gives how many, or
    /// nothing when there is no form for it here.
    pub fn encode(&mut self, inst: &Instruction, ahead: &Ahead) -> Option<usize> {
        match inst {
            Instruction::Copy { dst, src, .. } | Instruction::Bitcast { dst, src, .. } => {
                let (to, from) = (self.register(dst)?, self.operand(src)?);
                self.copy(to, from);
            }
            Instruction::IntBinary {
                op,
                ty,
                dst,
                lhs,
                rhs,
            } if is_word(ty) => {
                let (to, left, right) = (self.register(dst)?, self.whole(lhs)?, self.whole(rhs)?);
                if matches!(to, Place::Xmm(_)) {
                    return None;
                }
                self.int_binary(*op, to, left, right);
            }
            Instruction::IntConvert {
                from,
                to,
                signed: true,
                dst,
                src,
            } if *from == MirType::Scalar(ScalarType::I32) && is_word(to) => {
                let (to, from) = (self.register(dst)?, self.whole(src)?);
                let home = Self::worked_in(to, Place::Is(0));
                let from = self.rm(from, RAX);
                self.emit(0, true, false, &[0x63], home, from);
                self.copy(to, Place::Gp(home));
            }
            Instruction::IntToFloat {
                from,
                to,
                signed: true,
                dst,
                src,
            } if is_word(from) && *to == F64 => {
                let (to, from) = (self.register(dst)?, self.whole(src)?);
                let home = match to {
                    Place::Xmm(home) => home,
                    _ => 0,
                };
                // The instruction keeps the upper half, and would wait for the old value.
                self.emit(0, false, false, &[0x0F, 0x57], home, Rm::Reg(home));
                let from = self.rm(from, RAX);
                self.emit(0xF2, true, false, &[0x0F, 0x2A], home, from);
                self.copy(to, Place::Xmm(home));
            }
            Instruction::FloatBinary {
                op,
                ty,
                dst,
                lhs,
                rhs,
            } if *ty == F64 => {
                let (to, left, right) =
                    (self.register(dst)?, self.operand(lhs)?, self.operand(rhs)?);
                let opcode = match op {
                    FloatBinOp::FAdd => 0x58,
                    FloatBinOp::FMul => 0x59,
                    FloatBinOp::FSub => 0x5C,
                    FloatBinOp::FDiv => 0x5E,
                };
                let home = match to {
                    Place::Xmm(home) if right != to || left == to => home,
                    _ => 0,
                };
                let right = self.double_rm(right, 1);
                self.copy(Place::Xmm(home), left);
                self.emit(0xF2, false, false, &[0x0F, opcode], home, right);
                self.copy(to, Place::Xmm(home));
            }
            Instruction::FloatUnary {
                op: FloatUnOp::FNeg,
                ty,
                dst,
                src,
            } if *ty == F64 => {
                let (to, from) = (self.register(dst)?, self.operand(src)?);
                self.copy(Place::Gp(RAX), from);
                // btc rax, 63
                self.emit(0, true, false, &[0x0F, 0xBA], 7, Rm::Reg(RAX));
                self.code.push(63);
                self.copy(to, Place::Gp(RAX));
            }
            Instruction::Load {
                ty,
                dst,
                addr: AddressMode::BaseOffset { base, offset, .. },
                ..
            } => {
                let (to, base) = (self.register(dst)?, self.register(base)?);
                let opcode: &[u8] = match ty {
                    MirType::Scalar(ScalarType::I64 | ScalarType::Ptr | ScalarType::F64) => &[0x8B],
                    MirType::Scalar(ScalarType::I32) => &[0x63],
                    MirType::Scalar(ScalarType::I16) => &[0x0F, 0xBF],
                    MirType::Scalar(ScalarType::I8) => &[0x0F, 0xBE],
                    _ => return None,
                };
                let from = self.address(base, *offset)?;
                match to {
                    Place::Xmm(home) if *opcode == [0x8B] => {
                        self.emit(0xF3, false, false, &[0x0F, 0x7E], home, from)
                    }
                    Place::Gp(home) => self.emit(0, true, false, opcode, home, from),
                    to => {
                        self.emit(0, true, false, opcode, RAX, from);
                        self.copy(to, Place::Gp(RAX));
                    }
                }
            }
            Instruction::Store {
                ty,
                src,
                addr: AddressMode::BaseOffset { base, offset, .. },
                ..
            } if is_word(ty) || *ty == F64 => {
                let (from, base) = (self.operand(src)?, self.register(base)?);
                let to = self.address(base, *offset)?;
                match from {
                    Place::Xmm(home) => self.emit(0x66, false, false, &[0x0F, 0xD6], home, to),
                    Place::Gp(home) => self.emit(0, true, false, &[0x89], home, to),
                    Place::Is(value) if i32::try_from(value).is_ok() => {
                        self.emit(0, true, false, &[0xC7], 0, to);
                        self.code.extend_from_slice(&(value as i32).to_le_bytes());
                    }
                    from => {
                        self.copy(Place::Gp(RCX), from);
                        self.emit(0, true, false, &[0x89], RCX, to);
                    }
                }
            }
            Instruction::IntCmp {
                op,
                ty,
                dst,
                lhs,
                rhs,
            } if is_word(ty) => {
                let (to, left, right) = (self.register(dst)?, self.whole(lhs)?, self.whole(rhs)?);
                let condition = self.compare(*op, left, right);
                return Some(self.outcome(dst, to, condition, ahead));
            }
            Instruction::FloatCmp {
                op,
                ty,
                dst,
                lhs,
                rhs,
            } if *ty == F64 => {
                let (above, orderly) = match op {
                    FloatCmpOp::Gt => (true, 0x7),
                    FloatCmpOp::Ge => (true, 0x3),
                    FloatCmpOp::Lt => (false, 0x7),
                    FloatCmpOp::Le => (false, 0x3),
                    _ => return None,
                };
                let (to, left, right) =
                    (self.register(dst)?, self.operand(lhs)?, self.operand(rhs)?);
                let (first, second) = if above { (left, right) } else { (right, left) };
                let second = self.double_rm(second, 1);
                let first = match first {
                    Place::Xmm(home) => home,
                    first => {
                        self.copy(Place::Xmm(0), first);
                        0
                    }
                };
                self.emit(0x66, false, false, &[0x0F, 0x2E], first, second);
                return Some(self.outcome(dst, to, orderly, ahead));
            }
            Instruction::Jmp { target } => self.jump(target, ahead.next_block),
            Instruction::Br {
                cond,
                true_target,
                false_target,
            } => {
                match self.register(cond)? {
                    Place::Gp(home) => self.emit(0, false, home >= 4, &[0x84], home, Rm::Reg(home)),
                    Place::Slot(slot) => {
                        self.emit(0, false, false, &[0x80], 7, Rm::Mem(RBP, slot));
                        self.code.push(0);
                    }
                    _ => return None,
                }
                self.branch(0x5, true_target, false_target, ahead.next_block);
            }
            Instruction::Ret { value: Some(value) } if self.returns.is_some_and(is_word) => {
                let value = self.whole(value)?;
                self.copy(Place::Gp(RAX), value);
                if !ahead.at_the_end {
                    self.goto(&[0xE9], EXIT_LABEL);
                }
            }
            _ => return None,
        }
        Some(1)
    }

    fn address(&mut self, base: Place, offset: i16) -> Option<Rm> {
        let base = match base {
            Place::Gp(home) => home,
            Place::Slot(_) => {
                self.copy(Place::Gp(RAX), base);
                RAX
            }
            _ => return None,
        };
        Some(Rm::Mem(base, i32::from(offset)))
    }

    fn int_binary(&mut self, op: IntBinOp, to: Place, mut left: Place, mut right: Place) {
        let swaps = matches!(
            op,
            IntBinOp::Add | IntBinOp::Mul | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor
        );
        if swaps && (right == to || matches!(left, Place::Is(_))) {
            std::mem::swap(&mut left, &mut right);
        }
        let small = match right {
            Place::Is(value) => i32::try_from(value).ok(),
            _ => None,
        };
        match op {
            IntBinOp::Add | IntBinOp::Sub | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor => {
                // The number of the operation: it is in the opcode and beside an immediate.
                let code = match op {
                    IntBinOp::Add => 0,
                    IntBinOp::Or => 1,
                    IntBinOp::And => 4,
                    IntBinOp::Sub => 5,
                    _ => 6,
                };
                let home = Self::worked_in(to, right);
                if let Some(small) = small {
                    let moved = match op {
                        IntBinOp::Add => Some(small),
                        IntBinOp::Sub => small.checked_neg(),
                        _ => None,
                    };
                    if let (Some(moved), Place::Gp(from)) = (moved, left)
                        && from != home
                    {
                        self.emit(0, true, false, &[0x8D], home, Rm::Mem(from, moved));
                    } else {
                        self.copy(Place::Gp(home), left);
                        self.with_number(code, Rm::Reg(home), small);
                    }
                } else {
                    let right = self.rm(right, RCX);
                    self.copy(Place::Gp(home), left);
                    self.emit(0, true, false, &[code << 3 | 3], home, right);
                }
                self.copy(to, Place::Gp(home));
            }
            IntBinOp::Mul => {
                let home = Self::worked_in(to, right);
                if let Some(small) = small {
                    let left = self.rm(left, RCX);
                    self.emit(0, true, false, &[0x69], home, left);
                    self.code.extend_from_slice(&small.to_le_bytes());
                } else {
                    let right = self.rm(right, RCX);
                    self.copy(Place::Gp(home), left);
                    self.emit(0, true, false, &[0x0F, 0xAF], home, right);
                }
                self.copy(to, Place::Gp(home));
            }
            IntBinOp::Shl | IntBinOp::LShr | IntBinOp::AShr => {
                let code = match op {
                    IntBinOp::Shl => 4,
                    IntBinOp::LShr => 5,
                    _ => 7,
                };
                let home = Self::worked_in(to, Place::Is(0));
                if let Place::Is(count) = right {
                    self.copy(Place::Gp(home), left);
                    self.emit(0, true, false, &[0xC1], code, Rm::Reg(home));
                    self.code.push(count as u8 & 63);
                } else {
                    self.copy(Place::Gp(RCX), right);
                    self.copy(Place::Gp(home), left);
                    self.emit(0, true, false, &[0xD3], code, Rm::Reg(home));
                }
                self.copy(to, Place::Gp(home));
            }
            IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem => {
                let right = self.rm(right, RCX);
                self.copy(Place::Gp(RAX), left);
                if matches!(op, IntBinOp::SDiv | IntBinOp::SRem) {
                    self.code.extend_from_slice(&[0x48, 0x99]);
                    self.emit(0, true, false, &[0xF7], 7, right);
                } else {
                    self.emit(0, false, false, &[0x31], RDX, Rm::Reg(RDX));
                    self.emit(0, true, false, &[0xF7], 6, right);
                }
                let rest = matches!(op, IntBinOp::URem | IntBinOp::SRem);
                self.copy(to, Place::Gp(if rest { RDX } else { RAX }));
            }
        }
    }

    /// `add`, `or`, `and`, `sub`, `xor` or `cmp` with a number.
    fn with_number(&mut self, code: u8, with: Rm, value: i32) {
        if let Ok(value) = i8::try_from(value) {
            self.emit(0, true, false, &[0x83], code, with);
            self.code.push(value as u8);
        } else {
            self.emit(0, true, false, &[0x81], code, with);
            self.code.extend_from_slice(&value.to_le_bytes());
        }
    }

    /// Sets the flags and gives the condition's number.
    fn compare(&mut self, op: IntCmpOp, left: Place, right: Place) -> u8 {
        let small = match right {
            Place::Is(value) => i32::try_from(value).ok(),
            _ => None,
        };
        match (left, right, small) {
            (Place::Gp(home), _, Some(0)) => {
                self.emit(0, true, false, &[0x85], home, Rm::Reg(home))
            }
            (Place::Gp(_) | Place::Slot(_), _, Some(small)) => {
                let left = self.rm(left, RAX);
                self.with_number(7, left, small);
            }
            _ => {
                let right = self.rm(right, RCX);
                let left = match left {
                    Place::Gp(home) => home,
                    left => {
                        self.copy(Place::Gp(RAX), left);
                        RAX
                    }
                };
                self.emit(0, true, false, &[0x3B], left, right);
            }
        }
        match op {
            IntCmpOp::Eq => 0x4,
            IntCmpOp::Ne => 0x5,
            IntCmpOp::SLt => 0xC,
            IntCmpOp::SLe => 0xE,
            IntCmpOp::SGt => 0xF,
            IntCmpOp::SGe => 0xD,
            IntCmpOp::ULt => 0x2,
            IntCmpOp::ULe => 0x6,
            IntCmpOp::UGt => 0x7,
            IntCmpOp::UGe => 0x3,
        }
    }

    /// Writes a comparison's result, and takes the branch on it when that comes next: nothing
    /// written here changes the flags.
    fn outcome(&mut self, dst: &Register, to: Place, condition: u8, ahead: &Ahead) -> usize {
        let branch = match ahead.following {
            Some(Instruction::Br {
                cond,
                true_target,
                false_target,
            }) if cond == dst => Some((true_target, false_target)),
            _ => None,
        };
        let forgotten = branch.is_some()
            && matches!(to, Place::Gp(_))
            && matches!((dst, ahead.after_following), (Register::Virtual(vreg), Some(live)) if !self.homes.is_among(vreg, live));
        if !forgotten {
            let home = Self::worked_in(to, Place::Is(0));
            self.emit(
                0,
                false,
                home >= 4,
                &[0x0F, 0x90 | condition],
                0,
                Rm::Reg(home),
            );
            self.emit(0, false, home >= 4, &[0x0F, 0xB6], home, Rm::Reg(home));
            self.copy(to, Place::Gp(home));
        }
        let Some((yes, no)) = branch else {
            return 1;
        };
        self.branch(condition, yes, no, ahead.next_block);
        2
    }

    fn goto(&mut self, opcode: &[u8], label: &str) {
        self.code.extend_from_slice(opcode);
        self.fixups.push((self.code.len(), label.to_string()));
        self.code.extend_from_slice(&[0; 4]);
    }

    fn jump(&mut self, target: &str, next: Option<&str>) {
        if next != Some(target) {
            self.goto(&[0xE9], target);
        }
    }

    fn branch(&mut self, condition: u8, yes: &str, no: &str, next: Option<&str>) {
        if next == Some(yes) {
            self.goto(&[0x0F, 0x80 | condition ^ 1], no);
        } else {
            self.goto(&[0x0F, 0x80 | condition], yes);
            self.jump(no, next);
        }
    }
}

/// Whether what is live after the instruction matters: the general encoder may overwrite some of
/// it, or a comparison before it needs no result.
pub(super) fn asks_for_live(inst: &Instruction) -> bool {
    match inst {
        Instruction::Br { .. } => true,
        Instruction::Copy { .. }
        | Instruction::Bitcast { .. }
        | Instruction::IntBinary { .. }
        | Instruction::IntConvert { .. }
        | Instruction::IntToFloat { .. }
        | Instruction::FloatBinary { .. }
        | Instruction::FloatUnary { .. }
        | Instruction::Load { .. }
        | Instruction::Store { .. } => false,
        _ => !inst.is_terminator() && overwrites(inst, Home::Gp(6)),
    }
}

/// Whether the general encoder uses the register for itself in this instruction.
fn overwrites(inst: &Instruction, home: Home) -> bool {
    match inst {
        Instruction::Call { .. } | Instruction::CallIndirect { .. } => {
            matches!(home, Home::Xmm(_) | Home::Gp(6..=11))
        }
        // These make do with rax, rbx, rcx, rdx, xmm0 and xmm1.
        Instruction::Copy { .. }
        | Instruction::Bitcast { .. }
        | Instruction::IntBinary { .. }
        | Instruction::IntConvert { .. }
        | Instruction::IntCmp { .. }
        | Instruction::IntToFloat { .. }
        | Instruction::FloatToInt { .. }
        | Instruction::FloatBinary { .. }
        | Instruction::FloatUnary { .. }
        | Instruction::FloatCmp { .. }
        | Instruction::Load { .. }
        | Instruction::Store { .. } => false,
        _ => matches!(home, Home::Gp(6 | 7 | 10 | 11)),
    }
}
#[cfg(all(test, target_arch = "x86_64", unix))]
mod tests {
    use lamina_mir::{Block, Function, IntOverflowOp, MemoryAttrs, Module, Parameter, Signature};

    use super::*;
    use crate::assembler::x86_64::ALL_IN_SLOTS;
    use crate::runtime::RasRuntime;

    const WHOLES: u32 = 26;
    const DOUBLES: u32 = 22;
    const WORDS: usize = 64;

    struct Random(u64);

    impl Random {
        fn below(&mut self, end: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 20) as u32 % end
        }

        fn number(&mut self) -> i64 {
            match self.below(6) {
                0 => 0,
                1 => 1,
                2 => i64::from(self.below(256)) - 128,
                3 => i64::from(self.0 as i32),
                4 => self.0 as i64,
                _ => i64::MIN,
            }
        }

        fn whole(&mut self) -> Register {
            Register::Virtual(VirtualReg::gpr(1 + self.below(WHOLES)))
        }

        fn double(&mut self) -> Register {
            Register::Virtual(VirtualReg::fpr(self.below(DOUBLES)))
        }

        fn whole_operand(&mut self) -> Operand {
            match self.below(4) {
                0 => Operand::Immediate(Immediate::I64(self.number())),
                _ => self.whole().into(),
            }
        }

        fn double_operand(&mut self) -> Operand {
            match self.below(6) {
                0 => Operand::Immediate(Immediate::F64(f64::from(self.below(9)) - 4.0)),
                _ => self.double().into(),
            }
        }

        fn address(&mut self) -> AddressMode {
            let offset = 8 * self.below(WORDS as u32) as i16;
            AddressMode::BaseOffset {
                address_space: Default::default(),
                base: memory(),
                offset,
            }
        }

        fn compare(&mut self, dst: Register) -> Instruction {
            use FloatCmpOp as F;
            use IntCmpOp as I;
            if self.below(3) == 0 {
                let op = [F::Eq, F::Ne, F::Lt, F::Le, F::Gt, F::Ge][self.below(6) as usize];
                return Instruction::FloatCmp {
                    op,
                    ty: F64,
                    dst,
                    lhs: self.double_operand(),
                    rhs: self.double_operand(),
                };
            }
            let op = [
                I::Eq,
                I::Ne,
                I::SLt,
                I::SLe,
                I::SGt,
                I::SGe,
                I::ULt,
                I::ULe,
                I::UGt,
                I::UGe,
            ][self.below(10) as usize];
            Instruction::IntCmp {
                op,
                ty: I64,
                dst,
                lhs: self.whole_operand(),
                rhs: self.whole_operand(),
            }
        }

        fn instruction(&mut self, block: &mut Block) {
            use IntBinOp as B;
            let i32_ty = MirType::Scalar(ScalarType::I32);
            let instruction = match self.below(20) {
                0..=5 => {
                    let op = [
                        B::Add,
                        B::Sub,
                        B::Mul,
                        B::And,
                        B::Or,
                        B::Xor,
                        B::Shl,
                        B::LShr,
                        B::AShr,
                    ][self.below(9) as usize];
                    Instruction::IntBinary {
                        op,
                        ty: I64,
                        dst: self.whole(),
                        lhs: self.whole_operand(),
                        rhs: self.whole_operand(),
                    }
                }
                6 => {
                    let by = self.whole();
                    let odd = Instruction::IntBinary {
                        op: B::Or,
                        ty: I64,
                        dst: by.clone(),
                        lhs: self.whole_operand(),
                        rhs: Immediate::I64(1).into(),
                    };
                    block.push(odd);
                    let half = Instruction::IntBinary {
                        op: B::LShr,
                        ty: I64,
                        dst: by.clone(),
                        lhs: by.clone().into(),
                        rhs: Immediate::I64(1).into(),
                    };
                    block.push(half);
                    let odd = Instruction::IntBinary {
                        op: B::Or,
                        ty: I64,
                        dst: by.clone(),
                        lhs: by.clone().into(),
                        rhs: Immediate::I64(1).into(),
                    };
                    block.push(odd);
                    let op = [B::UDiv, B::SDiv, B::URem, B::SRem][self.below(4) as usize];
                    Instruction::IntBinary {
                        op,
                        ty: I64,
                        dst: self.whole(),
                        lhs: self.whole_operand(),
                        rhs: by.into(),
                    }
                }
                7 => {
                    // Only the low half of a narrow result means anything.
                    let dst = self.whole();
                    block.push(Instruction::IntBinary {
                        op: B::Add,
                        ty: i32_ty,
                        dst: dst.clone(),
                        lhs: self.whole().into(),
                        rhs: self.whole().into(),
                    });
                    Instruction::IntConvert {
                        from: i32_ty,
                        to: I64,
                        signed: self.below(2) == 0,
                        dst: dst.clone(),
                        src: dst.into(),
                    }
                }
                8 => Instruction::IntConvert {
                    from: i32_ty,
                    to: I64,
                    signed: self.below(4) != 0,
                    dst: self.whole(),
                    src: self.whole_operand(),
                },
                9 | 10 => {
                    let op = [
                        FloatBinOp::FAdd,
                        FloatBinOp::FSub,
                        FloatBinOp::FMul,
                        FloatBinOp::FDiv,
                    ][self.below(4) as usize];
                    Instruction::FloatBinary {
                        op,
                        ty: F64,
                        dst: self.double(),
                        lhs: self.double_operand(),
                        rhs: self.double_operand(),
                    }
                }
                11 => {
                    let op = if self.below(2) == 0 {
                        FloatUnOp::FNeg
                    } else {
                        FloatUnOp::FSqrt
                    };
                    Instruction::FloatUnary {
                        op,
                        ty: F64,
                        dst: self.double(),
                        src: self.double_operand(),
                    }
                }
                12 => Instruction::IntToFloat {
                    from: I64,
                    to: F64,
                    signed: true,
                    dst: self.double(),
                    src: self.whole_operand(),
                },
                13 => Instruction::FloatToInt {
                    from: F64,
                    to: I64,
                    signed: true,
                    dst: self.whole(),
                    src: self.double_operand(),
                },
                14 => {
                    let ty = [
                        I64,
                        i32_ty,
                        MirType::Scalar(ScalarType::I16),
                        MirType::Scalar(ScalarType::I8),
                    ][self.below(4) as usize];
                    let (ty, dst) = if self.below(3) == 0 {
                        (F64, self.double())
                    } else {
                        (ty, self.whole())
                    };
                    Instruction::Load {
                        ty,
                        dst,
                        addr: self.address(),
                        attrs: MemoryAttrs::default(),
                    }
                }
                15 => {
                    let ty = [I64, i32_ty, MirType::Scalar(ScalarType::I8)][self.below(3) as usize];
                    let (ty, src) = if self.below(3) == 0 {
                        (F64, self.double_operand())
                    } else {
                        (ty, self.whole_operand())
                    };
                    Instruction::Store {
                        ty,
                        src,
                        addr: self.address(),
                        attrs: MemoryAttrs::default(),
                    }
                }
                16 => match self.below(3) {
                    0 => Instruction::Copy {
                        ty: I64,
                        dst: self.whole(),
                        src: self.whole_operand(),
                    },
                    1 => Instruction::Copy {
                        ty: F64,
                        dst: self.double(),
                        src: self.double_operand(),
                    },
                    _ => Instruction::Bitcast {
                        from: I64,
                        to: F64,
                        dst: self.double(),
                        src: self.whole_operand(),
                    },
                },
                17 => {
                    let dst = self.whole();
                    self.compare(dst)
                }
                18 if self.below(2) == 0 => Instruction::IntOverflow {
                    op: IntOverflowOp::Add,
                    ty: I64,
                    signed: true,
                    dst: self.whole(),
                    lhs: self.whole_operand(),
                    rhs: self.whole_operand(),
                },
                18 => Instruction::Select {
                    ty: I64,
                    dst: self.whole(),
                    cond: self.whole(),
                    true_val: self.whole_operand(),
                    false_val: self.whole_operand(),
                },
                _ => {
                    let args: Vec<Operand> =
                        (0..self.below(8)).map(|_| self.whole_operand()).collect();
                    Instruction::CallIndirect {
                        target: Immediate::I64(wipe as *const () as i64).into(),
                        arg_types: vec![I64; args.len()],
                        arg_aggregates: vec![None; args.len()],
                        args,
                        variadic_fixed: None,
                        ret: Some(self.whole()),
                        ret_ty: Some(I64),
                        ret_aggregate: None,
                    }
                }
            };
            block.push(instruction);
        }
    }

    fn memory() -> Register {
        Register::Virtual(VirtualReg::gpr(0))
    }

    /// Leaves nothing in the registers a callee may use.
    extern "C" fn wipe(first: i64, second: i64) -> i64 {
        // SAFETY: every register written is named.
        unsafe {
            std::arch::asm!(
                "mov rcx, -1",
                "mov rdx, rcx",
                "mov rsi, rcx",
                "mov rdi, rcx",
                "mov r8, rcx",
                "mov r9, rcx",
                "mov r10, rcx",
                "mov r11, rcx",
                "movq xmm2, rcx",
                "movq xmm3, rcx",
                "movq xmm4, rcx",
                "movq xmm5, rcx",
                "movq xmm6, rcx",
                "movq xmm7, rcx",
                "movq xmm8, rcx",
                "movq xmm9, rcx",
                "movq xmm10, rcx",
                "movq xmm11, rcx",
                "movq xmm12, rcx",
                "movq xmm13, rcx",
                "movq xmm14, rcx",
                "movq xmm15, rcx",
                clobber_abi("C"),
            );
        }
        let _ = (first, second);
        77
    }

    /// Loops over blocks with jumps ahead, then writes every value to memory.
    fn program(random: &mut Random) -> Module {
        let left = Register::Virtual(VirtualReg::gpr(1000));
        let more = Register::Virtual(VirtualReg::gpr(1001));
        let params = (0..4)
            .map(|id| Parameter::new(Register::Virtual(VirtualReg::gpr(id)), I64))
            .collect();
        let mut function = Function::new(Signature::new("f").with_params(params).with_return(I64));
        let mut block = Block::new("start");
        for id in 4..=WHOLES {
            block.push(Instruction::Copy {
                ty: I64,
                dst: Register::Virtual(VirtualReg::gpr(id)),
                src: Immediate::I64(random.number()).into(),
            });
        }
        for id in 0..DOUBLES {
            let value = Immediate::F64(f64::from(random.below(100)) / 8.0);
            block.push(Instruction::Copy {
                ty: F64,
                dst: Register::Virtual(VirtualReg::fpr(id)),
                src: value.into(),
            });
        }
        block.push(Instruction::Copy {
            ty: I64,
            dst: left.clone(),
            src: Immediate::I64(7).into(),
        });
        block.push(Instruction::Jmp { target: "0".into() });
        function.add_block(block);
        let blocks = 2 + random.below(8);
        for index in 0..blocks {
            let mut block = Block::new(index.to_string());
            for _ in 0..random.below(14) {
                random.instruction(&mut block);
            }
            let (one, other) = (
                index + 1 + random.below(blocks - index),
                index + 1 + random.below(blocks - index),
            );
            if random.below(4) != 0 {
                let cond = random.whole();
                block.push(random.compare(cond.clone()));
                block.push(Instruction::Br {
                    cond,
                    true_target: one.to_string(),
                    false_target: other.to_string(),
                });
            } else if random.below(2) == 0 {
                block.push(Instruction::Jmp {
                    target: one.to_string(),
                });
            }
            function.add_block(block);
        }
        let mut block = Block::new(blocks.to_string());
        block.push(Instruction::IntBinary {
            op: IntBinOp::Sub,
            ty: I64,
            dst: left.clone(),
            lhs: left.clone().into(),
            rhs: Immediate::I64(1).into(),
        });
        block.push(Instruction::IntCmp {
            op: IntCmpOp::SGt,
            ty: I64,
            dst: more.clone(),
            lhs: left.into(),
            rhs: Immediate::I64(0).into(),
        });
        block.push(Instruction::Br {
            cond: more,
            true_target: "0".into(),
            false_target: "end".into(),
        });
        function.add_block(block);
        let mut block = Block::new("end");
        let ids = (1..=WHOLES)
            .map(|id| (I64, VirtualReg::gpr(id)))
            .chain((0..DOUBLES).map(|id| (F64, VirtualReg::fpr(id))));
        for (at, (ty, vreg)) in ids.enumerate() {
            let addr = AddressMode::BaseOffset {
                address_space: Default::default(),
                base: memory(),
                offset: 8 * (WORDS + at) as i16,
            };
            block.push(Instruction::Store {
                ty,
                src: Register::Virtual(vreg).into(),
                addr,
                attrs: MemoryAttrs::default(),
            });
        }
        block.push(Instruction::Ret {
            value: Some(Register::Virtual(VirtualReg::gpr(5)).into()),
        });
        function.add_block(block);
        let mut module = Module::new("random");
        module.add_function(function);
        module
    }

    fn outcome_of(module: &Module, in_slots: bool) -> (i64, Vec<i64>) {
        ALL_IN_SLOTS.set(in_slots);
        let host = lamina_platform::Target::detect_host().expect("a known host");
        let memory =
            RasRuntime::new(host.architecture, host.operating_system).compile_to_memory(module);
        ALL_IN_SLOTS.set(false);
        let memory = memory.expect("the module compiles");
        // SAFETY: the module's function has this signature.
        let run = unsafe { memory.entry_fn::<extern "C" fn(*mut i64, i64, i64, i64) -> i64>() };
        let mut words: Vec<i64> = (0..WORDS as i64 * 2)
            .map(|at| at.wrapping_mul(0x1234_5678_9ABC))
            .collect();
        let result = run(words.as_mut_ptr(), 3, -9, i64::MAX);
        (result, words)
    }

    #[test]
    fn values_in_registers_come_out_as_from_slots() {
        for seed in 1..=3000u64 {
            let module = program(&mut Random(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            assert_eq!(
                outcome_of(&module, false),
                outcome_of(&module, true),
                "seed {seed}"
            );
        }
    }
}

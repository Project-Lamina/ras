//! Which virtual registers of a function live in a machine register for all of it.
//!
//! The encoder's scratch registers (rax, rcx, rdx, rbx, xmm0, xmm1) are never given out. The
//! rest go to the most used values first, no two of which are live at the same time.

use std::collections::HashMap;

use lamina_mir::{Function, Instruction, Register, RegisterClass, VirtualReg};

/// A machine register by its number in the encoding.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Home {
    Gp(u8),
    Xmm(u8),
}

const CALLEE_SAVED: [u8; 4] = [12, 13, 14, 15];
/// More values than this stay in memory, the least used first.
const MOST_CANDIDATES: usize = 2048;
const DEEPEST: u32 = 5;

#[derive(Clone, Default)]
pub(super) struct Bits(Vec<u64>);

impl Bits {
    fn new(len: usize) -> Self {
        Self(vec![0; len.div_ceil(64)])
    }

    fn set(&mut self, at: usize) {
        self.0[at / 64] |= 1 << (at % 64);
    }

    fn clear(&mut self, at: usize) {
        self.0[at / 64] &= !(1 << (at % 64));
    }

    fn has(&self, at: usize) -> bool {
        self.0[at / 64] >> (at % 64) & 1 != 0
    }

    /// Whether anything was added.
    fn join(&mut self, other: &Self) -> bool {
        let mut grew = false;
        for (word, more) in self.0.iter_mut().zip(&other.0) {
            grew |= more & !*word != 0;
            *word |= more;
        }
        grew
    }

    /// Joins what `other` has and `but` has not.
    fn join_without(&mut self, other: &Self, but: &Self) -> bool {
        let mut grew = false;
        for ((word, more), but) in self.0.iter_mut().zip(&other.0).zip(&but.0) {
            grew |= more & !but & !*word != 0;
            *word |= more & !but;
        }
        grew
    }

    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter().enumerate().flat_map(|(index, word)| {
            let mut left = *word;
            std::iter::from_fn(move || {
                let bit = left.trailing_zeros();
                left = left.checked_sub(1)? & left;
                Some(index * 64 + bit as usize)
            })
        })
    }
}

/// What an instruction does to the values, by their numbers.
#[derive(Clone, Copy)]
struct Fact {
    defines: Option<u32>,
    /// Its part of `Facts::uses`.
    uses: (u32, u32),
    is_call: bool,
    ends: bool,
}

/// What to know about a function's instructions, read once.
#[derive(Default)]
struct Facts {
    blocks: Vec<Vec<Fact>>,
    uses: Vec<u32>,
}

#[derive(Default)]
pub(super) struct Homes {
    homes: HashMap<VirtualReg, Home>,
    values: Vec<VirtualReg>,
    numbers: HashMap<VirtualReg, usize>,
    given: Vec<Option<Home>>,
    facts: Facts,
    live_in: Vec<Bits>,
    blocks: HashMap<String, usize>,
}

fn is_call(inst: &Instruction) -> bool {
    matches!(
        inst,
        Instruction::Call { .. } | Instruction::CallIndirect { .. }
    )
}

fn targets(inst: &Instruction) -> Vec<&str> {
    match inst {
        Instruction::Jmp { target } => vec![target],
        Instruction::Br {
            true_target,
            false_target,
            ..
        } => vec![true_target, false_target],
        Instruction::Switch { cases, default, .. } => cases
            .iter()
            .map(|(_, target)| target.as_str())
            .chain([default.as_str()])
            .collect(),
        _ => Vec::new(),
    }
}

impl Homes {
    pub fn choose(func: &Function, windows: bool) -> Self {
        let mut found = Self::default();
        let instructions = || {
            func.blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .map(|inst| &inst.instr)
        };
        // A register named by the module may be one of ours.
        let named = |reg: &Register| matches!(reg, Register::Physical(_));
        if instructions()
            .any(|inst| inst.def_reg().is_some_and(named) || inst.use_regs().into_iter().any(named))
        {
            return found;
        }
        for (index, block) in func.blocks.iter().enumerate() {
            found.blocks.insert(block.label.clone(), index);
        }

        let weights = found.block_weights(func);
        let mut uses: HashMap<VirtualReg, u64> = HashMap::new();
        for (block, weight) in func.blocks.iter().zip(&weights) {
            for inst in &block.instructions {
                for reg in inst.use_regs().into_iter().chain(inst.def_reg()) {
                    if let Register::Virtual(vreg) = reg
                        && vreg.class != RegisterClass::Vec
                    {
                        *uses.entry(*vreg).or_default() += weight;
                    }
                }
            }
        }
        for inst in instructions() {
            if let Instruction::StackAddr { slot, .. } = inst {
                uses.remove(slot);
            }
        }
        let mut order: Vec<(VirtualReg, u64)> = uses.into_iter().collect();
        order.sort_by_key(|(vreg, weight)| (std::cmp::Reverse(*weight), *vreg));
        order.truncate(MOST_CANDIDATES);
        found.values = order.iter().map(|(vreg, _)| *vreg).collect();
        found.numbers = found
            .values
            .iter()
            .enumerate()
            .map(|(number, vreg)| (*vreg, number))
            .collect();
        found.facts = found.read(func);
        found.find_live(func);
        found.give_out(func, &order, &weights, windows);
        found
    }

    /// How often a block runs, guessed from the loops around it. One that calls out is taken
    /// for a slow path.
    fn block_weights(&self, func: &Function) -> Vec<u64> {
        let mut starts = vec![0i32; func.blocks.len() + 1];
        for (index, block) in func.blocks.iter().enumerate() {
            for target in block
                .instructions
                .iter()
                .flat_map(|inst| targets(&inst.instr))
            {
                if let Some(to) = self.blocks.get(target).filter(|to| **to <= index) {
                    starts[*to] += 1;
                    starts[index + 1] -= 1;
                }
            }
        }
        let mut depth = 0i32;
        func.blocks
            .iter()
            .zip(starts)
            .map(|(block, change)| {
                depth += change;
                let weight = 8u64 << (3 * (depth.max(0) as u32).min(DEEPEST));
                if block.instructions.iter().any(|inst| is_call(&inst.instr)) {
                    weight / 8
                } else {
                    weight
                }
            })
            .collect()
    }

    fn number(&self, reg: &Register) -> Option<usize> {
        match reg {
            Register::Virtual(vreg) => self.numbers.get(vreg).copied(),
            Register::Physical(_) => None,
        }
    }

    fn read(&self, func: &Function) -> Facts {
        let mut facts = Facts::default();
        for block in &func.blocks {
            let read = |inst: &Instruction| {
                let start = facts.uses.len() as u32;
                let uses = inst.use_regs();
                facts.uses.extend(
                    uses.into_iter()
                        .filter_map(|reg| self.number(reg))
                        .map(|number| number as u32),
                );
                Fact {
                    defines: inst
                        .def_reg()
                        .and_then(|reg| self.number(reg))
                        .map(|number| number as u32),
                    uses: (start, facts.uses.len() as u32),
                    is_call: is_call(inst),
                    ends: inst.is_terminator(),
                }
            };
            let block = block
                .instructions
                .iter()
                .map(|inst| &inst.instr)
                .map(read)
                .collect();
            facts.blocks.push(block);
        }
        facts
    }

    fn uses(&self, fact: &Fact) -> &[u32] {
        &self.facts.uses[fact.uses.0 as usize..fact.uses.1 as usize]
    }

    /// What is live after a jump, of what the blocks it leads to need.
    fn live_after_jump(&self, inst: &Instruction, live: &mut Bits) {
        live.0.fill(0);
        for target in targets(inst) {
            if let Some(there) = self
                .blocks
                .get(target)
                .and_then(|index| self.live_in.get(*index))
            {
                live.join(there);
            }
        }
    }

    /// Calls `each` for the instructions of a block from last to first with what is live after
    /// them, and returns what is live before the first.
    fn walk_back(
        &self,
        func: &Function,
        index: usize,
        mut each: impl FnMut(usize, &Fact, &Bits),
    ) -> Bits {
        // A block that does not end in a jump runs into the next one.
        let mut live = self
            .live_in
            .get(index + 1)
            .cloned()
            .unwrap_or_else(|| Bits::new(self.values.len()));
        for (at, fact) in self.facts.blocks[index].iter().enumerate().rev() {
            if fact.ends {
                self.live_after_jump(&func.blocks[index].instructions[at].instr, &mut live);
            }
            each(at, fact, &live);
            if let Some(number) = fact.defines {
                live.clear(number as usize);
            }
            for number in self.uses(fact) {
                live.set(*number as usize);
            }
        }
        live
    }

    fn find_live(&mut self, func: &Function) {
        let count = self.values.len();
        self.live_in = vec![Bits::new(count); func.blocks.len()];
        // What each block passes through to the blocks before it, by the jumps out of it.
        let mut kept = Vec::with_capacity(func.blocks.len());
        let mut leads: Vec<Vec<usize>> = Vec::with_capacity(func.blocks.len());
        for (index, block) in func.blocks.iter().enumerate() {
            let first_end = self.facts.blocks[index].iter().position(|fact| fact.ends);
            let end = first_end.unwrap_or(block.instructions.len());
            let mut written = Bits::new(count);
            for fact in &self.facts.blocks[index][..(end + 1).min(block.instructions.len())] {
                for number in &self.facts.uses[fact.uses.0 as usize..fact.uses.1 as usize] {
                    if !written.has(*number as usize) {
                        self.live_in[index].set(*number as usize);
                    }
                }
                if let Some(number) = fact.defines {
                    written.set(number as usize);
                }
            }
            kept.push(written);
            leads.push(match first_end {
                Some(at) => {
                    let to = targets(&block.instructions[at].instr);
                    to.into_iter()
                        .filter_map(|target| self.blocks.get(target).copied())
                        .collect()
                }
                None => (index + 1..func.blocks.len()).take(1).collect(),
            });
        }
        loop {
            let mut grew = false;
            for index in (0..func.blocks.len()).rev() {
                let mut live = std::mem::take(&mut self.live_in[index]);
                for to in &leads[index] {
                    if *to != index {
                        grew |= live.join_without(&self.live_in[*to], &kept[index]);
                    }
                }
                self.live_in[index] = live;
            }
            if !grew {
                return;
            }
        }
    }

    fn give_out(
        &mut self,
        func: &Function,
        order: &[(VirtualReg, u64)],
        weights: &[u64],
        windows: bool,
    ) {
        let count = self.values.len();
        let mut apart = vec![Bits::new(count); count];
        let mut across_calls = vec![0u64; count];
        for (index, weight) in weights.iter().enumerate() {
            self.walk_back(func, index, |_, fact, live| {
                let defined = fact.defines.map(|number| number as usize);
                if let Some(number) = defined {
                    apart[number].join(live);
                }
                if fact.is_call {
                    for other in live.iter().filter(|other| Some(*other) != defined) {
                        across_calls[other] += weight;
                    }
                }
            });
        }
        // Parameters are all there when the function begins, beside what it reads before it
        // writes.
        let mut first = self.live_in.first().cloned().unwrap_or_default();
        for number in func
            .sig
            .params
            .iter()
            .filter_map(|param| self.number(&param.reg))
        {
            first.set(number);
        }
        for number in first.iter() {
            apart[number].join(&first);
        }
        for number in 0..count {
            for other in apart[number].clone().iter() {
                apart[other].set(number);
            }
        }

        let caller_saved: &[u8] = if windows {
            &[8, 9, 10, 11]
        } else {
            &[8, 9, 10, 11, 6, 7]
        };
        let doubles = 2..if windows { 6u8 } else { 16 };
        let mut given: Vec<Option<Home>> = vec![None; count];
        for (number, (vreg, weight)) in order.iter().enumerate() {
            let free = |home: &Home| {
                apart[number]
                    .iter()
                    .all(|other| other == number || given[other] != Some(*home))
            };
            // A caller-saved register is put away and taken back at each call.
            let pays = *weight > 2 * across_calls[number];
            let unsaved = caller_saved
                .iter()
                .filter(|_| pays)
                .map(|reg| Home::Gp(*reg));
            let saved = CALLEE_SAVED.iter().map(|reg| Home::Gp(*reg));
            given[number] = match vreg.class {
                RegisterClass::Gpr if across_calls[number] > 0 => saved.chain(unsaved).find(free),
                RegisterClass::Gpr => unsaved.chain(saved).find(free),
                RegisterClass::Fpr => doubles.clone().filter(|_| pays).map(Home::Xmm).find(free),
                RegisterClass::Vec => None,
            };
        }
        self.homes = self
            .values
            .iter()
            .zip(&given)
            .filter_map(|(vreg, home)| Some((*vreg, (*home)?)))
            .collect();
        self.given = given;
    }

    pub fn of(&self, vreg: &VirtualReg) -> Option<Home> {
        self.homes.get(vreg).copied()
    }

    /// The registers whose old values the function must put back.
    pub fn to_restore(&self) -> Vec<u8> {
        CALLEE_SAVED
            .into_iter()
            .filter(|reg| self.homes.values().any(|home| *home == Home::Gp(*reg)))
            .collect()
    }

    /// For each instruction of a block that `asks`, what is live after it.
    pub fn live_after(
        &self,
        func: &Function,
        index: usize,
        asks: impl Fn(&Instruction) -> bool,
    ) -> Vec<Option<Bits>> {
        let instructions = &func.blocks[index].instructions;
        let mut after = vec![None; instructions.len()];
        if !self.homes.is_empty() && instructions.iter().any(|inst| asks(&inst.instr)) {
            self.walk_back(func, index, |at, _, live| {
                if asks(&instructions[at].instr) {
                    after[at] = Some(live.clone());
                }
            });
        }
        after
    }

    /// The values with a home among these.
    pub fn with_homes(&self, live: &Bits) -> impl Iterator<Item = (VirtualReg, Home)> {
        live.iter()
            .filter_map(|number| Some((self.values[number], self.given[number]?)))
    }

    pub fn is_among(&self, vreg: &VirtualReg, live: &Bits) -> bool {
        self.numbers
            .get(vreg)
            .is_none_or(|number| live.has(*number))
    }
}

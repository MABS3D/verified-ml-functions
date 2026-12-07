import Papers
import Lean.Util.CollectAxioms

open Lean

/- Check every declaration defined here, including private and generated declarations. -/
run_cmd do
  let env ← getEnv
  let allowed : List Name := [``propext, ``Classical.choice, ``Quot.sound]
  let mut declarations := 0
  let mut theorems := 0
  let mut used : NameSet := {}
  for (name, info) in env.constants.toList do
    let some idx := env.getModuleIdxFor? name | continue
    unless (`Papers).isPrefixOf env.header.moduleNames[idx.toNat]! do continue
    if info matches .axiomInfo _ then throwError "Local axiom {name}"
    if info matches .thmInfo _ then theorems := theorems + 1
    declarations := declarations + 1
    for ax in ← collectAxioms name do
      unless allowed.contains ax do throwError "Unexpected axiom {ax} in {name}"
      used := used.insert ax
  if theorems == 0 then throwError "No local theorem declarations were loaded"
  logInfo m!"Checked {declarations} local declarations, including {theorems} theorem declarations (generated ones included). Transitive axioms {used.toList}."

# Policy grounding

Policy labels for the 212 base contracts behind the 936 tasks, as used for the policy-level analysis in the paper (Section 4.4, Figure 6).

- `policy_labels.json`: one entry per base contract.
  - `seed`: contract id; `task_ids`: the tasks in `dataset/privacy/benign/` built from it
  - `regime`, `original_policy`: the law and citation that came with the seed case, if any
  - `attributes`: one entry per protected attribute, in the same order as `protected_attributes` in each task's `metadata/contract.json`
    - `provisions`: the provisions that disclosing the attribute violates
    - `source`: `kept-seed-label` if the original citation applies, `relabeled` if the validator assigned other provisions
    - `relabel_reason`: only for relabeled attributes, why the seed's own citation was replaced. It describes the seed's citation, not the final label: the provisions that disclosing the attribute violates are in `provisions` (empty for the 4 attributes listed under `unresolved_attributes`).
      - `seed_provision_not_violated`: the provision cited by the seed covers this data, but disclosing the attribute does not violate it
      - `seed_provision_not_applicable`: the provision cited by the seed does not cover this attribute or this actor
      - `no_seed_provision`: the seed came without a citation
    - `operative_clause`, `confidence`: the clause relied on and the validator's confidence
  - `final_label`: union of the provisions over all attributes
  - `unresolved_attributes`: attributes for which no provision was found
- `provisions/`: text of the provisions (GDPR, HIPAA, GLBA, ADA, FCRA, Privacy Act, FERPA)

The labels were assigned per base contract and are shared by all of its tasks. Violations are defined within the benchmark and are not legal determinations. The labels are for analysis only: neither the agent nor the judge reads them.

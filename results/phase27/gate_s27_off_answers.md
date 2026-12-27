# Gate S27: three full OFF answers (thinking off)

First sample (child 0) for each of three gate compounds, verbatim. For reading by eye.

## LiZnPO4 (child 0, seed 27120000000, 383 tokens, clipped False)

```
{
  "precursors": [
    {"formula": "Li2CO3", "amount": 1.0},
    {"formula": "ZnO", "amount": 1.0},
    {"formula": "H3PO4", "amount": 1.0}
  ],
  "operations": [
    {"type": "mix", "temperature_c": 25, "time_h": 0.5, "atmosphere": "inert", "media": "air"},
    {"type": "calcine", "temperature_c": 800, "time_h": 12, "atmosphere": "inert", "media": "alumina"},
    {"type": "sinter", "temperature_c": 1000, "time_h": 24, "atmosphere": "inert", "media": "alumina"},
    {"type": "cool", "temperature_c": 500, "time_h": 48, "atmosphere": "inert", "media": "air"}
  ],
  "thermodynamic_checks": [
    {"type": "stoichiometric_constraint", "species": "O2", "moles_per_formula_unit": 0.25, "role": "consumed"},
    {"type": "competing_phase", "formula": "LiZnPO3", "form_energy_per_atom": -3.25},
    {"type": "hull_stability", "formula": "LiZn(PO4)2", "e_above_hull": 0.15},
    {"type": "oxidation_state", "element": "Zn", "avg_valence": 2.0, "requires_atmosphere": "inert"}
  ]
}
```

## KNiPO4 (child 0, seed 27120240000, 344 tokens, clipped False)

```
{
  "precursors": [
    {"formula": "K2CO3", "amount": 1.0},
    {"formula": "Ni(NO3)2", "amount": 1.0},
    {"formula": "H3PO4", "amount": 1.0}
  ],
  "operations": [
    {"type": "mix", "temperature_c": 25, "time_h": 0.5, "atmosphere": "inert", "media": "air"},
    {"type": "calcine", "temperature_c": 600, "time_h": 4, "atmosphere": "inert", "media": "air"},
    {"type": "sinter", "temperature_c": 900, "time_h": 12, "atmosphere": "inert", "media": "air"},
    {"type": "cool", "temperature_c": 600, "time_h": 12, "atmosphere": "inert", "media": "air"}
  ],
  "thermodynamic_checks": [
    {"type": "stoichiometric_constraint", "species": "O2", "moles_per_formula_unit": 0.125, "role": "consumed"},
    {"type": "competing_phase", "formula": "K2Ni(PO4)2", "form_energy_per_atom": -2.75},
    {"type": "hull_stability", "formula": "KNiPO4", "e_above_hull": 0.005}
  ]
}
```

## BaLiBO3 (child 0, seed 27120040000, 378 tokens, clipped False)

```
{
  "precursors": [
    {"formula": "BaCO3", "amount": 1.0},
    {"formula": "LiBO2", "amount": 1.0},
    {"formula": "H2O", "amount": 0.5}
  ],
  "operations": [
    {"type": "mix", "temperature_c": 25, "time_h": 0.5, "atmosphere": "inert", "media": "air"},
    {"type": "calcine", "temperature_c": 800, "time_h": 12, "atmosphere": "inert", "media": "alumina"},
    {"type": "sinter", "temperature_c": 1200, "time_h": 24, "atmosphere": "inert", "media": "alumina"},
    {"type": "cool", "temperature_c": 600, "time_h": 48, "atmosphere": "inert", "media": "air"}
  ],
  "thermodynamic_checks": [
    {"type": "oxidation_state", "element": "B", "avg_valence": 3.0, "requires_atmosphere": "inert"},
    {"type": "competing_phase", "formula": "BaLi2B2O6", "form_energy_per_atom": -2.98},
    {"type": "stoichiometric_constraint", "species": "O2", "moles_per_formula_unit": 0.5, "role": "consumed"},
    {"type": "hull_stability", "formula": "BaLiBO3", "e_above_hull": 0.002}
  ]
}
```

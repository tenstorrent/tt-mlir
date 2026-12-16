// RUN: ttmlir-opt %s --split-input-file --verify-diagnostics

// Use the verbose spelling to pass the list directly after the mnemonic.
// expected-error @+1 {{expected 4 dimensions, got 3}}
#bad_coord = #ttcore<chip_coord 1x2x3>

// -----

// expected-error @+1 {{expected 4 dimensions, got 5}}
#bad_coord = #ttcore<chip_coord 1x2x3x4x5>

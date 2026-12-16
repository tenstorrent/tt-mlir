// RUN: ttmlir-opt %s --split-input-file --verify-diagnostics

// Use the verbose spelling to pass the list directly after the mnemonic.
// expected-error @+1 {{expected 2 dimensions, got 1}}
#bad_shape = #ttnn<mesh_shape 1>

// -----

// expected-error @+1 {{expected 2 dimensions, got 3}}
#bad_shape = #ttnn<mesh_shape 1x2x3>

%% Regression checks for cdacwgt documented examples (Issue #155)

fprintf('[%s] cdacwgt documented example checks\n', mfilename);

%% 1. Example 1: 4-bit binary-weighted DAC with no bridges or parasitics
cd1 = [8 4 2 1];
cb1 = [0 0 0 0];
cp1 = [0 0 0 0];
[w1, ctot1] = cdacwgt(cd1, cb1, cp1);

expected_w1 = [8 4 2 1] / 15;
assert(max(abs(w1 - expected_w1)) < 1e-12, ...
    'cdacwgt Example 1 weight mismatch: max err %.3g', max(abs(w1 - expected_w1)));
assert(abs(ctot1 - 15) < 1e-12, ...
    'cdacwgt Example 1 ctot mismatch: got %.12g', ctot1);

%% 2. Example 2: 6-bit 3+3 segmented CDAC with a single bridge cap
cd2 = [4 2 1 4 2 1];
cb2 = [0 0 0 8/7 0 0];
cp2 = [0 0 0 0 0 1];
[w2, ctot2] = cdacwgt(cd2, cb2, cp2);

expected_w2 = [32 16 8 4 2 1] / 64;
assert(max(abs(w2 - expected_w2)) < 1e-12, ...
    'cdacwgt Example 2 weight mismatch: max err %.3g', max(abs(w2 - expected_w2)));
assert(abs(ctot2 - 8) < 1e-12, ...
    'cdacwgt Example 2 ctot mismatch: got %.12g', ctot2);

%% 3. Sanity check: adding a second bridge cb(2)=4 changes weights and ctot
cb3 = [0 4 0 8/7 0 0];
[w3, ctot3] = cdacwgt(cd2, cb3, cp2);

expected_w3 = [4/6, 1/6, 1/12, 1/24, 1/48, 1/96];
assert(max(abs(w3 - expected_w3)) < 1e-12, ...
    'cdacwgt two-bridge weight mismatch: max err %.3g', max(abs(w3 - expected_w3)));
assert(abs(ctot3 - 6) < 1e-12, ...
    'cdacwgt two-bridge ctot mismatch: got %.12g', ctot3);

%% Centralized Configuration for Dout Generation
common_gen_dout;

%%
sig = A * sin(ideal_phase) + DC; % Base sinewave

% stage parameters
N1 = 3;
G1 = 8;
N2 = 8;

offset1 = (1 - G1 * 1 / 2^N1) / 2;

msb = floor(sig*2^N1) / 2^N1; % stage 1
residue1 = sig - msb;

lsb = floor((G1 * residue1 + offset1)*2^N2) / 2^N2; % stage 2

msb_bits = binSaturate(msb*2^N1, N1);
lsb_bits = binSaturate(lsb*2^N2, N2);

dout = [msb_bits, lsb_bits];


R1 = log2(2^N1/G1); % redundancy of stage 1

% bit weights
w1 = 2.^((N1 + N2 - R1 - 1):-1:(N2 - R1));
w2 = 2.^((N2 - 1):-1:0);

weights = [w1, w2];
weights = weights / sum(weights);

ENoB1 = plotspec(msb_bits*w1', 'disp', false);
ENoB = plotspec(dout*weights', 'disp', false);
fprintf("[%s] [ENoB1 = %0.2f bits] [ENoB2 = %0.2f bits]\n", mfilename, ENoB1, ENoB);

figure('Position', [100, 100, 800, 600]);
bitchk(dout, weights);
title_str = sprintf('2-stage Pipeline (N1=%d, G1=%d, N2=%d)', N1, G1, N2);
title(title_str);

filename = fullfile(subFolder, sprintf("dout_Pipeline_%dbx%d_%db.csv", N1, G1, N2));
fprintf("[Save data into file] -> [%s]\n", filename);
writematrix(dout, filename);

function bits = binSaturate(x, N)
% Encode bits: Prevent digital overflow/wrap-around; saturate codes exceeding the maximum.
x = floor(x); % ensure integer
x = min(max(x, 0), 2^N-1); % saturate to [0, 2^N - 1]
bits = dec2bin(x, N) - '0'; % fixed width N bits
end

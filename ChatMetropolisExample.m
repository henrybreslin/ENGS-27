

% Metropolis sampler for target:
% pi(x) ∝ exp(-x^2/2) * (2 + sin(5x) + sin(2x))
% Uses a symmetric Normal proposal: x_new ~ N(x_old, sigma^2)

clear; clc;

%---------------------------
% User settings
%---------------------------
rng(1); % for reproducibility
x0 = 0; % initial state
sigma = 1.0; % proposal std (try 0.5–2.0; target acc ~ 0.3–0.5)
nKeep = 20000; % number of kept samples (post burn-in)
burnin = 2000; % burn-in iterations
thin = 1; % keep every 'thin'-th sample after burn-in
%---------------------------

totalIter = burnin + nKeep * thin;
samples = zeros(nKeep,1);

% Log of unnormalized target. Returns -Inf if the sinusoid factor <= 0.
logf = @(x) arrayfun(@(xi) logf_scalar(xi), x);

% Initialize
x = x0;
lp = logf(x);
if ~isfinite(lp)
    error('Initial point x0 has non-finite log-density. Choose a different x0.');
end

acc = 0; kept = 0;

for t = 1:totalIter
    % Propose
    xProp = x + sigma * randn();
    lpProp = logf(xProp);

    % Accept/reject (symmetric proposal)
    logAlpha = lpProp - lp; % if lpProp is -Inf this will be -Inf
    if log(rand) < logAlpha
        x = xProp;
        lp = lpProp;
        acc = acc + 1;
    end

    % Save after burn-in and per thinning
    if t > burnin && mod(t - burnin, thin) == 0
        kept = kept + 1;
        samples(kept) = x;
    end
end

accRate = acc / totalIter;
fprintf('Acceptance rate: %.3f\n', accRate);

%---------------------------
% Diagnostics and plots
%---------------------------

% Trace plot
figure;
subplot(2,1,1);
plot(samples, 'k-');
xlabel('Iteration (kept)'); ylabel('x');
title('Trace of samples');

% Histogram + overlay true (approximately normalized) density
subplot(2,1,2);
hold on;
% Histogram normalized to integrate to 1
histogram(samples, 'Normalization', 'pdf', 'EdgeColor', 'none', 'FaceColor', [0.3 0.6 0.9]);

% Build a grid and approximate normalization for the target
xx = linspace(-6, 6, 4000); % Renamed for clarity to avoid conflict with `x`
fx = exp(-0.5 * xx.^2) .* (2 + sin(5*xx) + sin(2*xx)); % Correct element-wise square and multipliers
fx = max(fx, 0); % numerical guard; the exact minimum is 0
dx = xx(2) - xx(1);
Zapprox = trapz(xx, fx); % approximate normalizing constant over [-6,6]
piApprox = fx / Zapprox; % approximate normalized density
plot(xx, piApprox, 'r-', 'LineWidth', 2);

xlabel('x'); ylabel('Density');
title('Histogram of samples with approximate target density');
legend('Samples (pdf)', 'Approx. target', 'Location', 'best');
grid on;
hold off;

%---------------------------
% Helper: scalar log target
%---------------------------
x2 = 2 * x;
x5 = 5 * x;
xsq = x * x;
function val = logf_scalar(x)
s = 2 + sin(5*x) + sin(2*x); % Calculate 5*x and 2*x directly
if s <= 0
    val = -Inf;
else
    val = -0.5 * x^2 + log(s); % Calculate x^2 directly
end
end

%% chat example 2
% MATLAB Code: Metropolis Algorithm with f(x), pi(x), and Histogram Overlay
% Bins are now controlled by the user-defined 'num_bins' variable.

% --- 1. Define the Unnormalized Target Function f(x) ---
f = @(x) exp(-x.^2 / 2) .* (2 + sin(5*x) + sin(2*x));

% --- 2. Metropolis Algorithm Parameters ---
N = 100;      % Number of samples to generate
sigma_prop = 1.5; % Standard deviation for the symmetric Gaussian proposal
burn_in = N/10;  % Number of initial samples to discard
thinning = 10;    % Take every 10th sample after burn-in
x_old = 0;       % Arbitrary starting point for the chain

% Initialize the chain
samples = zeros(N, 1);

% --- 3. MCMC Sampling Loop (The core, Z-independent part) ---
disp('Starting Metropolis Algorithm...');

for i = 1:N
    % (A) Propose a new state: x_new ~ N(x_old, sigma_prop^2)
    x_new = x_old + sigma_prop * randn();
    
    % (B) Calculate the Acceptance Ratio (A) using ONLY f(x)
    ratio = f(x_new) / f(x_old);
    A = min(1, ratio);
    
    % (C) Accept or Reject the move
    if rand() < A
        x_old = x_new; % Accept
    end
    
    % Store the current state
    samples(i) = x_old;
end

disp('Sampling complete.');

% --- 4. Process Samples ---
accepted_samples = samples(burn_in:thinning:end);
num_accepted = length(accepted_samples);

% --- 5. Visualization ---

figure; 
hold on;

% --- A. Calculate True Distributions (for the curves) ---
xmin_int = -10; xmax_int = 10;
Z = integral(f, xmin_int, xmax_int);
pi_x = @(x) f(x) / Z; % The normalized PDF

x_values = linspace(-5, 5, 500);
f_values = f(x_values);
pi_values = pi_x(x_values);

% --- B. Define custom bin properties using a separate variable ---
num_bins = 40; % <--- This variable now controls the bin size/count!
bin_limits = [-4, 4];
bin_edges = linspace(bin_limits(1), bin_limits(2), num_bins + 1);

% Plot f(x) - the unnormalized function (Dashed line)
plot(x_values, f_values, 'Color', [0.9 0.5 0], 'LineStyle', ':', 'LineWidth', 1.5, 'DisplayName', '$f(x)$ (Unnormalized, Area=Z)');

% Plot pi(x) - the true normalized PDF (Solid Blue line)
plot(x_values, pi_values, 'Color', [0 0 1], 'LineStyle', '-', 'LineWidth', 2.5, 'DisplayName', 'Target $\pi(x)$ (True PDF, Area=1)');

% --- C. Plot the Histogram of MCMC Samples using custom Bin Edges ---
% We pass the 'bin_edges' array to explicitly define the bins.
h = histogram(accepted_samples, bin_edges, 'Normalization', 'pdf', 'FaceColor', [0 0.7 0.7], 'EdgeColor', 'k', 'DisplayName', 'MCMC Samples Histogram');

% --- Add Text Annotations ---
text(-4.5, max(f_values) * 0.95, ['Area under $f(x) \approx Z = ', num2str(Z, '%.3f'), '$'], ...
    'Color', [0.9 0.5 0], 'FontSize', 9, 'Interpreter', 'latex', 'HorizontalAlignment', 'left');
text(4.5, max(pi_values) * 0.95, ['Area under $\pi(x) = 1$', newline, 'Bins used: ', num2str(num_bins)], ...
    'Color', [0 0 1], 'FontSize', 9, 'Interpreter', 'latex', 'HorizontalAlignment', 'right');

% --- Final Plot Settings ---
title('Metropolis Samples Overlayed on $f(x)$ and $\pi(x)$', 'Interpreter', 'latex');
xlabel('$x$', 'Interpreter', 'latex');
ylabel('Density / Value');
legend('show', 'Interpreter', 'latex', 'Location', 'northeast');
grid on;
box on;
hold off;
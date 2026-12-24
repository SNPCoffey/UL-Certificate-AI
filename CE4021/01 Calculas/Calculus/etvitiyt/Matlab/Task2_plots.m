%% Task 2.2
% Define the interval
x = 1:0.5:5;

% Define the function
f = 5*x.^3 - x + 1;

% Plot the function
plot(x, f, '-o');

% Add labels and title
xlabel('x');
ylabel('f(x)');
title('f(x) = 5x^3 - x + 1');

% Add grid
grid on;

% Plot f(x) = x^2

x = -3:0.01:3;
y = x.^2;

plot(x, y, 'LineWidth', 2);

xlabel('x');
ylabel('f(x)');
title('f(x) = x^2');

grid on

% Plot f(x) = x^2 and the points x = 2 and x = 2.1

x = -3:0.01:3;
y = x.^2;

plot(x, y, 'LineWidth', 2);
hold on;

% Points
plot(2, 4, 'o', 'MarkerSize', 8, 'LineWidth', 2);
plot(2.1, 4.41, 'o', 'MarkerSize', 8, 'LineWidth', 2);

xlabel('x');
ylabel('f(x)');
title('f(x) = x^2');

grid on;
hold off;

% Derivative approximation using a secant line
% Function: f(x) = x^2
% Point: x = 2
% Nearby point: x = 2.1

% Define the curve
x = -1:0.01:4;
y = x.^2;

% Define the two points
x1 = 2;
y1 = x1^2;

x2 = 2.1;
y2 = x2^2;

% Calculate the approximate slope of the secant
m_secant = (y2 - y1) / (x2 - x1);

% Exact derivative of x^2 is 2x
% Therefore, the exact tangent slope at x = 2 is:
m_tangent = 2*x1;

% Define x-values for the two straight lines
x_line = 1.5:0.01:2.5;

% Equation of the secant line
y_secant = y1 + m_secant*(x_line - x1);

% Equation of the tangent line
y_tangent = y1 + m_tangent*(x_line - x1);

% Plot the function
plot(x, y, 'LineWidth', 2);
hold on;

% Plot the secant line
plot(x_line, y_secant, '--', 'LineWidth', 2);

% Plot the tangent line
plot(x_line, y_tangent, ':', 'LineWidth', 2);

% Plot the two points
plot(x1, y1, 'o', 'MarkerSize', 8, 'LineWidth', 2);
plot(x2, y2, 'o', 'MarkerSize', 8, 'LineWidth', 2);

% Labels
xlabel('x');
ylabel('f(x)');
title('Derivative Approximation: Secant and Tangent');

% Add legend
legend('f(x) = x^2', ...
       'Secant line', ...
       'Tangent line', ...
       'P = (2,4)', ...
       'Q = (2.1,4.41)', ...
       'Location', 'northwest');

% Grid
grid on;

hold off;



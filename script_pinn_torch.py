import torch
import torch.nn as nn
import torch.autograd as autograd
import matplotlib.pyplot as plt
import numpy as np

# === Neural Network Definition (matches MATLAB network) ===
class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 10),   # hidden layer with 10 units
            nn.Sigmoid(),       # sigmoid activation
            nn.Linear(10, 1),   # output layer
            nn.Sigmoid()        # sigmoid output (matches MATLAB)
        )

    def forward(self, x):
        return self.net(x)

# === PINN Loss Function ===
def pinn_loss(model, x_interior, x_initial, k=1.0):
    x_interior.requires_grad = True
    y = model(x_interior)
    dy_dx = autograd.grad(y, x_interior, torch.ones_like(y), create_graph=True)[0]
    
    # ODE residual: dy/dx + 2xy = 0
    ode_residual = dy_dx + 2 * x_interior * y
    ode_loss = torch.mean(ode_residual**2)

    # Initial condition at x = 0: y(0) = 1
    y0_pred = model(x_initial)
    ic_loss = torch.mean((y0_pred - 1)**2)

    return ode_loss + k * ic_loss

# === Model and Training Setup ===
model = PINN()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

x_interior = torch.linspace(0, 2, 100).view(-1, 1)
x_initial = torch.tensor([[0.0]])

# === Training Loop ===
for epoch in range(5000):
    optimizer.zero_grad()
    loss = pinn_loss(model, x_interior, x_initial)
    loss.backward()
    optimizer.step()
    if epoch % 500 == 0:
        print(f'Epoch {epoch}, Loss: {loss.item():.6f}')

# === Prediction ===
x_test = torch.linspace(0, 4, 200).view(-1, 1)
with torch.no_grad():
    y_pred = model(x_test).numpy()

# Analytical solution: y(x) = exp(-x^2)
y_true = np.exp(-x_test.numpy()**2)

# === Plotting ===
plt.figure(figsize=(10, 6))
plt.plot(x_test, y_true, label='Analytical Solution $e^{-x^2}$', linewidth=2)
plt.plot(x_test, y_pred, '--', label='PINN Prediction', linewidth=2)
plt.axvline(x=2.0, color='gray', linestyle=':', label='Training Boundary (x=2)')

plt.xlabel('x')
plt.ylabel('y(x)')
plt.yscale('log')
plt.title(r'PINN Solution vs Analytical Solution for $\dot{y} = -2xy$')

plt.legend()
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.tight_layout()
plt.show()

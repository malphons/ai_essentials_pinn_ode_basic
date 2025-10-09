# & "C:/Users/marsh/OneDrive - MathWorks/ClientEngagements/xMarketing/2025_08_08_AIFI_NYU/BasicPINN/.venv/Scripts/Activate.ps1"
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Set float precision for stability
tf.keras.backend.set_floatx('float64')

# === Define the MATLAB-matching PINN ===
# def build_model():
#     model = tf.keras.Sequential([
#         tf.keras.layers.InputLayer(input_shape=(1,)),
#         tf.keras.layers.Dense(10, activation='sigmoid'),  # Hidden layer
#         tf.keras.layers.Dense(1, activation='sigmoid')    # Output layer
#     ])
#     return model
def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(10, activation=None, use_bias=True, input_shape=(1,)),  # Linear 1
        tf.keras.layers.Activation('sigmoid'),                                        # Sigmoid 1
        tf.keras.layers.Dense(1, activation=None, use_bias=True),                     # Linear 2
        tf.keras.layers.Activation('sigmoid')                                         # Sigmoid 2
    ])
    return model

# === PINN Loss ===
@tf.function
def compute_loss(model, x_interior, x_initial, k=1.0):
    with tf.GradientTape() as tape:
        tape.watch(x_interior)
        y = model(x_interior)
    dy_dx = tape.gradient(y, x_interior)
    ode_residual = dy_dx + 2 * x_interior * y
    ode_loss = tf.reduce_mean(tf.square(ode_residual))

    y0_pred = model(x_initial)
    ic_loss = tf.reduce_mean(tf.square(y0_pred - 1.0))

    return ode_loss + k * ic_loss

# === Training step ===
@tf.function
def train_step(model, optimizer, x_interior, x_initial):
    with tf.GradientTape() as tape:
        loss = compute_loss(model, x_interior, x_initial)
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return loss


# === Prepare training ===
model = build_model()
optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)

x_interior = tf.convert_to_tensor(np.linspace(0, 2, 100).reshape(-1, 1))
x_initial = tf.convert_to_tensor([[0.0]])

# === Train the model ===
for epoch in range(5000):
    loss = train_step(model, optimizer, x_interior, x_initial)
    if epoch % 500 == 0:
        print(f"Epoch {epoch}: Loss = {loss.numpy():.6e}")

# === Predict ===
x_test = np.linspace(0, 4, 200).reshape(-1, 1)
y_pred = model.predict(x_test)
y_true = np.exp(-x_test**2)

# === Plot ===
plt.figure(figsize=(10, 6))
plt.plot(x_test, y_true, label='Analytical Solution $e^{-x^2}$', linewidth=2)
plt.plot(x_test, y_pred, '--', label='PINN Prediction', linewidth=2)
plt.axvline(x=2.0, color='gray', linestyle=':', label='Training Boundary (x=2)')

plt.xlabel('x')
plt.ylabel('y(x)')
plt.yscale('log')
plt.title(r'PINN Solution vs Analytical Solution for $\dot{y} = -2xy$')
plt.grid(True, which='both', linestyle='--', linewidth=0.5)
plt.legend()
plt.tight_layout()
plt.show()

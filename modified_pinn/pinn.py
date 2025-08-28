
import tensorflow as tf
from layer import GradientLayer
from keras.layers import Layer

# Custom layer to handle concatenation operations
class CustomConcatLayer(Layer):
    def call(self, inputs):
        return tf.concat(inputs, axis=-1)

class PINN:
    def __init__(self, network, rho=1, nu=0.01):
        """
        Args:
            network: keras network model with input (x, y) and output (psi, p).
            rho: density.
            nu: viscosity.
        """
        self.network = network
        self.rho = rho
        self.nu = nu
        self.grads = GradientLayer(self.network)

    def build(self):
        """
        Build a PINN model for the steady Navier-Stokes equation.

        Returns:
            PINN model for the steady Navier-Stokes equation with
                input: [ (x, y) relative to equation,
                         (x, y) relative to boundary condition ],
                output: [ (u, v) relative to equation (must be zero),
                          (psi, psi) relative to boundary condition (psi is duplicated because outputs require the same dimensions),
                          (u, v) relative to boundary condition ]
        """

        # equation input: (x, y)
        xy_e = tf.keras.layers.Input(shape=(2,))
        # boundary condition input: (x, y)
        xy_b = tf.keras.layers.Input(shape=(2,))

        # Compute gradients relative to equation
        _, p_grads, u_grads, v_grads = self.grads(xy_e)
        _, p_x, p_y = p_grads
        u, u_x, u_y, u_xx, u_yy = u_grads
        v, v_x, v_y, v_xx, v_yy = v_grads

        # Compute equation loss
        # u_e = u * u_x + v * u_y + p_x / self.rho - self.nu * (u_xx + u_yy)
        # v_e = u * v_x + v * v_y + p_y / self.rho - self.nu * (v_xx + v_yy)
        
        u_e =  p_x / self.rho - self.nu * (u_xx + u_yy)
        v_e =  p_y / self.rho - self.nu * (v_xx + v_yy)

        # Use CustomConcatLayer for concatenation of u_e and v_e
        uv_e = CustomConcatLayer()([u_e, v_e])

        # Compute gradients relative to boundary condition
        psi_b, _, u_grads_b, v_grads_b = self.grads(xy_b)
        
        # Use CustomConcatLayer for concatenation of psi_b
        psi_b = CustomConcatLayer()([psi_b, psi_b])

        # Concatenate u and v boundary condition gradients
        uv_b = CustomConcatLayer()([u_grads_b[0], v_grads_b[0]])

        # Build and return the PINN model for the steady Navier-Stokes equation
        return tf.keras.models.Model(
            inputs=[xy_e, xy_b], outputs=[uv_e, psi_b, uv_b]
        )

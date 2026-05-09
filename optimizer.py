import tensorflow as tf


class Adam(tf.keras.optimizers.Optimizer):
    def __init__(self,lr,beta1,beta2,epsilon,**kwargs):
        super().__init__(lr,**kwargs)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.iterations = 0
        
    def build(self,variables):
        super().__init__(self,variables)
        self.m = [self.add_variable_from_reference(x, 'momentum') for x in variables]
        self.v = [self.add_variable_from_reference(x, 'momentum') for x in variables]
        
    def update_step(self,gradient,variable,lr):
        i = self._get_variable_index(variable)
        m = self.m[i]
        v = self.v[i]
        t = tf.cast(self.iterations + 1, tf.float32)
        m.assign(self.beta1 * m + (1 - self.beta1) * gradient)
        v.assign(self.beta2 * v + (1 - self.beta2) * tf.square(gradient))
        m_hat = m / (1 - tf.pow(self.beta1, t))
        v_hat = v / (1 - tf.pow(self.beta2, t))
        variable.assign_sub(lr * m_hat / (tf.sqrt(v_hat) + self.epsilon))
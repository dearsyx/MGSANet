import numpy as np
import tensorflow as tf
from keras.layers import *
from keras import backend as K


def my_init(shape, dtype=None):
    b = np.zeros((6,), dtype='float32')
    b[0] = 1
    b[4] = 1
    return tf.convert_to_tensor(b)


class GraphAttention(Layer):

    def __init__(self,
                 F,
                 F_=6,
                 attn_heads=32,
                 attn_heads_reduction='average',  # {'concat', 'average'}
                 dropout_rate=0.5,
                 activation='linear',
                 use_bias=True,
                 kernel_initializer='zeros',
                 bias_initializer='zeros',
                 attn_kernel_initializer='glorot_uniform',
                 kernel_regularizer=None,
                 bias_regularizer=None,
                 attn_kernel_regularizer=None,
                 activity_regularizer=None,
                 kernel_constraint=None,
                 bias_constraint=None,
                 attn_kernel_constraint=None,
                 **kwargs):
        if attn_heads_reduction not in {'concat', 'average'}:
            raise ValueError('Possbile reduction methods: concat, average')
        # self.name = name
        self.F = F
        self.F_ = F_  # Number of output features (F' in the paper)
        self.attn_heads = attn_heads  # Number of attention heads (K in the paper)
        self.attn_heads_reduction = attn_heads_reduction  # Eq. 5 and 6 in the paper
        self.dropout_rate = dropout_rate  # Internal dropout rate
        self.activation = activations.get(activation)  # Eq. 4 in the paper
        self.use_bias = use_bias

        self.kernel_initializer = initializers.get(kernel_initializer)
        if bias_initializer == 'zeros':
            self.bias_initializer = initializers.get(bias_initializer)
        else:
            self.bias_initializer = my_init
        self.attn_kernel_initializer = initializers.get(attn_kernel_initializer)

        self.kernel_regularizer = regularizers.get(kernel_regularizer)
        self.bias_regularizer = regularizers.get(bias_regularizer)
        self.attn_kernel_regularizer = regularizers.get(attn_kernel_regularizer)
        self.activity_regularizer = regularizers.get(activity_regularizer)

        self.kernel_constraint = constraints.get(kernel_constraint)
        self.bias_constraint = constraints.get(bias_constraint)
        self.attn_kernel_constraint = constraints.get(attn_kernel_constraint)
        self.supports_masking = False

        # Populated by build()
        self.kernels = []  # Layer kernels for attention heads
        self.biases = []  # Layer biases for attention heads
        self.attn_kernels = []  # Attention kernels for attention heads

        if attn_heads_reduction == 'concat':
            # Output will have shape (..., K * F')
            self.output_dim = self.F_ * self.attn_heads
        else:
            # Output will have shape (..., F')
            self.output_dim = self.F_

        super(GraphAttention, self).__init__(**kwargs)

    def build(self, input):
        # assert len(input) >= 2
        # Initialize weights for each attention head
        for head in range(self.attn_heads):
            # Layer kernel
            kernel = self.add_weight(shape=(self.F, self.F_),
                                     initializer=self.kernel_initializer,
                                     regularizer=self.kernel_regularizer,
                                     constraint=self.kernel_constraint,
                                     name='kernel_{}'.format(head) + self.name,
                                     trainable=True)
            self.kernels.append(kernel)

            # # Layer bias
            if self.use_bias:
                bias = self.add_weight(shape=(self.F_,),
                                       initializer=self.bias_initializer,
                                       regularizer=self.bias_regularizer,
                                       constraint=self.bias_constraint,
                                       name='bias_{}'.format(head) + self.name,
                                       trainable=True)
                self.biases.append(bias)

            # Attention kernels
            attn_kernel_self = self.add_weight(shape=(self.F_, 1),
                                               initializer=self.attn_kernel_initializer,
                                               regularizer=self.attn_kernel_regularizer,
                                               constraint=self.attn_kernel_constraint,
                                               name='attn_kernel_self_{}'.format(head) + self.name,
                                               trainable=True)
            attn_kernel_neighs = self.add_weight(shape=(self.F_, 1),
                                                 initializer=self.attn_kernel_initializer,
                                                 regularizer=self.attn_kernel_regularizer,
                                                 constraint=self.attn_kernel_constraint,
                                                 name='attn_kernel_neigh_{}'.format(head) + self.name,
                                                 trainable=True)
            self.attn_kernels.append([attn_kernel_self, attn_kernel_neighs])
        self.built = True

        # Initialize weights for each attention head
        # for head in range(self.attn_heads):
        #     # Layer kernel
        #     kernel = self.add_weight(shape=(self.F, self.F_),
        #                              initializer=self.kernel_initializer,
        #                              regularizer=self.kernel_regularizer,
        #                              constraint=self.kernel_constraint,
        #                              name='kernel_{}'.format(head)+self.name,
        #                              trainable=True)
        #     self.kernels.append(kernel)
        #
        #     # # Layer bias
        #     if self.use_bias:
        #         bias = self.add_weight(shape=(self.F_, ),
        #                                initializer=self.bias_initializer,
        #                                regularizer=self.bias_regularizer,
        #                                constraint=self.bias_constraint,
        #                                name='bias_{}'.format(head)+self.name,
        #                                trainable=True)
        #         self.biases.append(bias)
        #
        #     # Attention kernels
        #     attn_kernel_self = self.add_weight(shape=(self.F_, 1),
        #                                        initializer=self.attn_kernel_initializer,
        #                                        regularizer=self.attn_kernel_regularizer,
        #                                        constraint=self.attn_kernel_constraint,
        #                                        name='attn_kernel_self_{}'.format(head)+self.name,
        #                                        trainable=True)
        #     attn_kernel_neighs = self.add_weight(shape=(self.F_, 1),
        #                                          initializer=self.attn_kernel_initializer,
        #                                          regularizer=self.attn_kernel_regularizer,
        #                                          constraint=self.attn_kernel_constraint,
        #                                          name='attn_kernel_neigh_{}'.format(head)+self.name,
        #                                          trainable=True)
        #     self.attn_kernels.append([attn_kernel_self, attn_kernel_neighs])
        # self.built = True

    def call(self, inputs):
        X = inputs  # Node features (N x F)
        outputs = []
        # trans = Lambda(lambda x: tf.transpose(x,[0,2,1]))
        # no_feat = Lambda(lambda x: tf.matmul(x[0],x[1]))
        # dot = Lambda(lambda x: K.dot(x[0],x[1]))
        # softmax = Lambda(lambda x: K.softmax(x))
        # bias_add = Lambda(lambda x: K.bias_add(x[0],x[1]))
        # mean = Lambda(lambda x: K.mean(K.stack(x), axis=0), output_shape=(64,6))

        for head in range(self.attn_heads):
            kernel = self.kernels[head]  # W in the paper (F x F')
            attention_kernel = self.attn_kernels[head]  # Attention kernel a in the (2F' x 1)
            # paper  Compute inputs to attention network
            features = K.dot(X, kernel)  # (N x F')
            # Compute feature combinations
            # Note: [[a_1], [a_2]]^T [[Wh_i], [Wh_2]] = [a_1]^T [Wh_i] + [a_2]^T [Wh_j]
            attn_for_self = K.dot(features, attention_kernel[0])  # (N x 1), [a_1]^T [Wh_i]
            attn_for_neighs = K.dot(features, attention_kernel[1])  # (N x 1), [a_2]^T [Wh_j]
            # Attention head a(Wh_i, Wh_j) = a^T [[Wh_i], [Wh_j]]
            dense = attn_for_self + tf.transpose(attn_for_neighs, [0, 2, 1])  # (N x N) via broadcasting
            # Add nonlinearty
            dense = LeakyReLU(alpha=0.2)(dense)
            # Mask values before activation (Vaswani et al., 2017)
            # mask = -10e9 * (1.0 - A)
            # dense += mask
            # dense += A
            # Apply softmax to get attention coefficients
            dense = K.softmax(dense)  # (N x N)
            # Apply dropout to features and attention coefficients
            dropout_attn = Dropout(self.dropout_rate)(dense)  # (N x N)
            dropout_feat = Dropout(self.dropout_rate)(features)  # (N x F')

            # Linear combination with neighbors' features
            node_features = tf.matmul(dropout_attn,
                                      dropout_feat)  # K.dot(dropout_attn, dropout_feat) #tf.matmul(dropout_attn, dropout_feat)  # (N x F')

            if self.use_bias:
                node_features = K.bias_add(node_features, self.biases[head])
            # Add output of attention head to final output
            outputs.append(node_features)
        # Aggregate the heads' output according to the reduction method
        if self.attn_heads_reduction == 'concat':
            output = K.concatenate(outputs)  # (N x KF')
        else:
            output = K.mean(K.stack(outputs), axis=0)  # N x F')
        output = self.activation(output)
        return output

    def compute_output_shape(self, input_shape):
        output_shape = input_shape[0], input_shape[1], self.output_dim
        return output_shape

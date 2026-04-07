# -*- coding:UTF-8 -*-
from __future__ import print_function
from __future__ import absolute_import
from __future__ import division
from keras.layers import Flatten
from keras.layers import Conv2D
from keras.layers import Dense
import keras.backend
from keras.layers import *
from keras import backend as K
from .FixedBatchNormalization import FixedBatchNormalization
import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras.layers import Multiply, multiply
from .keras_layer_L2Normalization import L2Normalization
from .scale_bias import Scale_bias
from .MI import *
from .feat_extra import fe_ex
from .STN import BilinearInterpolation
from .GCN_GAT import GraphAttention
from keras.regularizers import l2
from .linalg_impl import pinv


# from .init_w import get_initial_weights

def clip_feat_8(feature):
    node_list = []
    for i in range(8):
        for j in range(4):
            node = Flatten()(feature[:, 8 * i:8 * (i + 1), 20 * j: 20 * (j + 1), :])
            node = K.expand_dims(node, 1)
            node_list.append(node)
    return node_list


def clip_feat_2(feature):
    node_list = []
    for i in range(16):
        for j in range(8):
            node = Flatten()(feature[:, 4 * i:4 * (i + 1), 10 * j: 10 * (j + 1), :])
            node = K.expand_dims(node, 1)
            node_list.append(node)
    return node_list


def clip_feat_4(feature):
    node_list = []
    for i in range(4):
        for j in range(2):
            node = Flatten()(feature[:, 16 * i:16 * (i + 1), 40 * j: 40 * (j + 1), :])
            node = K.expand_dims(node, 1)
            node_list.append(node)
    return node_list


def Mat(mat_ri):
    batch = mat_ri.shape[0] // 2
    mat_r = tf.reshape(mat_ri[0:batch, :, :], (batch, 2, 3))
    mat_i = tf.reshape(mat_ri[batch:, :, :], (batch, 2, 3))
    row_to_add = [0., 0., 1.]
    mat_r_1 = pinv(mat_r)
    mat_r_1 = tf.transpose(mat_r_1, [0, 2, 1])
    mat_r_1 = tf.map_fn(lambda x: tf.concat((x, [row_to_add]), axis=0), mat_r_1)
    mat_i = tf.map_fn(lambda x: tf.concat((x, [row_to_add]), axis=0), mat_i)
    # mat_r_1 = tf.matrix_inverse(mat_r)
    mat = tf.matmul(mat_r_1, mat_i)
    mat = mat[:, :2, :]
    mat = tf.reshape(mat, (batch, 1, 6))

    return mat


def identity_block(input_tensor, input_tensor_mix, kernel_size, filters, stage, block, dila=(1, 1), modality='',
                   noadd=True, trainable=True):
    nb_filter1, nb_filter2, nb_filter3 = filters

    if K.image_data_format() == 'channels_last':
        bn_axis = 3
    else:
        bn_axis = 1

    conv_name_base = 'res' + str(stage) + block + '_branch'
    bn_name_base = 'bn' + str(stage) + block + '_branch'

    x = Convolution2D(nb_filter1, (1, 1), name=conv_name_base + '2a' + modality, trainable=trainable)(input_tensor_mix)
    x = FixedBatchNormalization(axis=bn_axis, name=bn_name_base + '2a' + modality)(x)
    x = Activation('relu')(x)

    x = Convolution2D(nb_filter2, (kernel_size, kernel_size), dilation_rate=dila, padding='same',
                      name=conv_name_base + '2b' + modality, trainable=trainable)(x)
    x = FixedBatchNormalization(axis=bn_axis, name=bn_name_base + '2b' + modality)(x)
    x = Activation('relu')(x)

    x = Convolution2D(nb_filter3, (1, 1), name=conv_name_base + '2c' + modality, trainable=trainable)(x)
    x = FixedBatchNormalization(axis=bn_axis, name=bn_name_base + '2c' + modality)(x)
    # add in the DMAF block
    if noadd:
        return x, input_tensor
    # normal
    x = Add()([x, input_tensor])
    x = Activation('relu')(x)
    return x


def conv_block(input_tensor, input_tensor_mix, kernel_size, filters, stage, block, strides=(2, 2), dila=(1, 1),
               modality='', noadd=True, trainable=True):
    nb_filter1, nb_filter2, nb_filter3 = filters
    if K.image_data_format() == 'channels_last':
        bn_axis = 3
    else:
        bn_axis = 1

    conv_name_base = 'res' + str(stage) + block + '_branch'
    bn_name_base = 'bn' + str(stage) + block + '_branch'

    x = Convolution2D(nb_filter1, (1, 1), strides=strides, name=conv_name_base + '2a' + modality, trainable=trainable)(
        input_tensor_mix)
    x = FixedBatchNormalization(axis=bn_axis, name=bn_name_base + '2a' + modality)(x)
    x = Activation('relu')(x)

    x = Convolution2D(nb_filter2, (kernel_size, kernel_size), dilation_rate=dila, padding='same',
                      name=conv_name_base + '2b' + modality, trainable=trainable)(x)
    x = FixedBatchNormalization(axis=bn_axis, name=bn_name_base + '2b' + modality)(x)
    x = Activation('relu')(x)

    x = Convolution2D(nb_filter3, (1, 1), name=conv_name_base + '2c' + modality, trainable=trainable)(x)
    x = FixedBatchNormalization(axis=bn_axis, name=bn_name_base + '2c' + modality)(x)

    shortcut = Convolution2D(nb_filter3, (1, 1), strides=strides, name=conv_name_base + '1' + modality,
                             trainable=trainable)(input_tensor)
    shortcut = FixedBatchNormalization(axis=bn_axis, name=bn_name_base + '1' + modality)(shortcut)
    # add in the DMAF block
    if noadd:
        return x, shortcut
    # normal
    x = Add()([x, shortcut])
    x = Activation('relu')(x)
    return x


weight_average = Lambda(lambda x: x * 0.5)
weight_multiply = Lambda(lambda x: x[0] * x[1])
weight_div = Lambda(lambda x: tf.div(x[0], x[1]))
subtract_feature = Lambda(lambda x: tf.subtract(x[0], x[1]))


# DMAF module
def DM_aware_fusion(x, x_lwir):
    subtracted = subtract_feature([x, x_lwir])
    subtracted_weight = GlobalAveragePooling2D()(subtracted)
    excitation_weight = Activation('tanh')(subtracted_weight)

    subtracted2 = subtract_feature([x_lwir, x])
    subtracted_weight2 = GlobalAveragePooling2D()(subtracted2)
    excitation_weight2 = Activation('tanh')(subtracted_weight2)

    x_weight = multiply([x, excitation_weight])
    x_lwir_weight = multiply([x_lwir, excitation_weight2])

    x_mix = Add()([x_lwir_weight, x])  # 差异特征 x_weight，x_lwir_weight
    x_lwir_mix = Add()([x_lwir, x_weight])
    return x_mix, x_lwir_mix


# illumination mechanism
def illumination_mechanism(input_tensor_rgb, trainable=True):
    if K.image_data_format() == 'channels_last':  # bn_axis = 3
        bn_axis = 3
    else:
        bn_axis = 1
    # normalize the input
    tf_resize_images = Lambda(lambda x: tf.image.resize_bilinear(x, [56, 56]))
    tf_div = Lambda(lambda x: x / 255)
    tf_original1 = Lambda(lambda x: x[:, :, :, 0] + 103.939)
    tf_original2 = Lambda(lambda x: x[:, :, :, 1] + 116.779)
    tf_original3 = Lambda(lambda x: x[:, :, :, 2] + 123.68)
    tf_expand_dims = Lambda(lambda x: tf.expand_dims(x, -1))

    img_input_rgb1 = tf_original1(input_tensor_rgb)
    img_input_rgb1 = tf_expand_dims(img_input_rgb1)
    img_input_rgb2 = tf_original2(input_tensor_rgb)
    img_input_rgb2 = tf_expand_dims(img_input_rgb2)
    img_input_rgb3 = tf_original3(input_tensor_rgb)
    img_input_rgb3 = tf_expand_dims(img_input_rgb3)
    img_input_rgb_pre = Concatenate()([img_input_rgb1, img_input_rgb2, img_input_rgb3])

    img_input_concat_resize = tf_resize_images(img_input_rgb_pre)
    img_input_concat_resize = tf_div(img_input_concat_resize)

    # predict the w_n,w_d
    img_input_concat_stage1 = Convolution2D(64, (3, 3), strides=(1, 1), name='illuminate_aware_stage1', padding='same',
                                            kernel_initializer='glorot_normal', trainable=trainable)(
        img_input_concat_resize)
    img_input_concat_stage1 = FixedBatchNormalization(axis=bn_axis, name='illuminate_aware_stage1_bn')(
        img_input_concat_stage1)
    img_input_concat_stage1 = Activation('relu')(img_input_concat_stage1)
    img_input_concat_stage1 = MaxPooling2D((3, 3), strides=(2, 2), padding='same')(img_input_concat_stage1)

    img_input_concat_stage2 = Convolution2D(32, (3, 3), strides=(1, 1), name='illuminate_aware_stage2', padding='same',
                                            kernel_initializer='glorot_normal', trainable=trainable)(
        img_input_concat_stage1)
    img_input_concat_stage2 = FixedBatchNormalization(axis=bn_axis, name='illuminate_aware_stage2_bn')(
        img_input_concat_stage2)
    img_input_concat_stage2 = Activation('relu')(img_input_concat_stage2)
    img_input_concat_stage2 = MaxPooling2D((3, 3), strides=(2, 2), padding='same')(img_input_concat_stage2)
    img_input_concat_stage2 = Flatten()(img_input_concat_stage2)

    img_input_concat_dense = Dense(units=128, activation='relu', name='illuminate_aware_dense1')(
        img_input_concat_stage2)
    img_input_concat_dense = Dropout(0.5)(img_input_concat_dense)
    img_input_concat_dense = Dense(units=64, activation='relu', name='illuminate_aware_dense2')(img_input_concat_dense)
    img_input_concat_dense = Dropout(0.5)(img_input_concat_dense)
    w_n = Dense(units=1, activation='relu', name='illuminate_aware_dense3')(img_input_concat_dense)
    w_d = Dense(units=1, activation='relu', name='illuminate_aware_dense4')(img_input_concat_dense)
    illuminate_output = Concatenate()([w_n, w_d])
    # -----------------------------------------------------------------------------------------------------
    # w_low = Dense(units=1, activation='relu', name='illuminate_aware_dense5')(img_input_concat_dense)
    # w_strong = Dense(units=1, activation='relu', name='illuminate_aware_dense6')(img_input_concat_dense)
    # illuminate_output = Concatenate()([w_n_l,w_low,w_strong,w_d_l])
    #
    # tf_add = Lambda(lambda x: (x[0] + x[1])-0.15)
    # w_n = tf_add([w_n_l,w_low])
    # w_d = tf_add([w_d_l,w_strong])
    # #-----------------------------------------------------------------------------------------------------
    w_n_weight = Activation('sigmoid')(w_n)  # LWIR
    w_d_weight = Activation('sigmoid')(w_d)  # RGB

    # predict the w_absolute(|w|)
    img_input_concat_stage22 = Convolution2D(32, (3, 3), strides=(1, 1), name='illuminate_aware_stage22',
                                             padding='same', kernel_initializer='glorot_normal', trainable=trainable)(
        img_input_concat_stage1)
    img_input_concat_stage22 = FixedBatchNormalization(axis=bn_axis, name='illuminate_aware_stage22_bn')(
        img_input_concat_stage22)
    img_input_concat_stage22 = Activation('relu')(img_input_concat_stage22)
    img_input_concat_stage22 = MaxPooling2D((3, 3), strides=(2, 2), padding='same')(img_input_concat_stage22)
    img_input_concat_stage22 = Flatten()(img_input_concat_stage22)

    img_input_concat_dense_alf = Dense(units=128, activation='sigmoid', name='illuminate_aware_dense1_alf')(
        img_input_concat_stage22)
    img_input_concat_dense_alf = Dropout(0.5)(img_input_concat_dense_alf)
    img_input_concat_dense_alf = Dense(units=64, activation='sigmoid', name='illuminate_aware_dense2_alf')(
        img_input_concat_dense_alf)
    img_input_concat_dense_alf = Dropout(0.5)(img_input_concat_dense_alf)
    w_absolute = Dense(units=1, activation='sigmoid', name='illuminate_aware_dense3_alf')(img_input_concat_dense_alf)

    illuminate_aware_alf_value = Scale_bias(gamma_init=1.0, beta_init=0.0,
                                            name='illuminate_aware_alf_value_scale_bais')(w_absolute)

    tf_half_add = Lambda(lambda x: 0.5 + x)
    tf_sub = Lambda(lambda x: (x[0] - x[1]) * 0.5)
    # the final illumination weight
    w_n_illuminate = Activation('tanh')(w_n)  # LWIR
    w_d_illuminate = Activation('tanh')(w_d)  # RGB
    illuminate_rgb_positive = tf_sub([w_d_illuminate, w_n_illuminate])
    # illuminate_rgb_positive = tf_half_sub(w_n_illuminate)
    illuminate_aware_alf_pre = multiply([illuminate_rgb_positive, illuminate_aware_alf_value])
    w_rgb = tf_half_add(illuminate_aware_alf_pre)
    return illuminate_output, w_n_weight, w_d_weight, w_rgb


# illumination Gate
def Illumination_Gate(stage_rgb, stage_lwir, channel_num, bn_axis, w_d_weight, w_n_weight, stage_name='stage3',
                      trainable=True):
    stage_rgb = multiply([stage_rgb, w_d_weight])
    stage_lwir = multiply([stage_lwir, w_n_weight])
    stage_concat = Concatenate()([stage_rgb, stage_lwir])
    stage_concat = L2Normalization(gamma_init=10, name=stage_name + '_cat_bn_pre')(stage_concat)
    stage = Convolution2D(channel_num, (1, 1), strides=(1, 1), name=stage_name + '_concat_new', padding='same',
                          kernel_initializer='glorot_normal', trainable=trainable)(stage_concat)
    stage = FixedBatchNormalization(axis=bn_axis, name=stage_name + '_cat_bn_new')(stage)
    stage = Activation('relu')(stage)
    return stage, stage_rgb, stage_lwir


def ResNet_DMAF_Block(x, x_lwir, x_mix, x_lwir_mix, stage_order=3, identity_block_num=0, channel_size=128,
                      trainable=False):
    block_order = ['a', 'b', 'c', 'd', 'e', 'f']

    x, x_shortcut = conv_block(x, x_mix, 3, [channel_size, channel_size, channel_size * 4], stage=stage_order,
                               block='a', strides=(2, 2),
                               modality='', noadd=True, trainable=trainable)
    x_lwir, x_lwir_shortcut = conv_block(x_lwir, x_lwir_mix, 3, [channel_size, channel_size, channel_size * 4],
                                         stage=stage_order, block='a',
                                         strides=(2, 2), modality='_lwir', noadd=True, trainable=trainable)
    x_pre = Add()([x, x_shortcut])
    x_lwir_pre = Add()([x_lwir, x_lwir_shortcut])
    x = Activation('relu')(x_pre)
    x_lwir = Activation('relu')(x_lwir_pre)
    if identity_block_num == 0:
        return x, x_lwir
    x_mix, x_lwir_mix = DM_aware_fusion(x, x_lwir)

    for identity_i in range(identity_block_num):
        x, x_input_tensor = identity_block(x, x_mix, 3, [channel_size, channel_size, channel_size * 4],
                                           stage=stage_order, block=block_order[identity_i + 1], modality='',
                                           noadd=True, trainable=trainable)
        x_lwir, x_lwir_input_tensor = identity_block(x_lwir, x_lwir_mix, 3,
                                                     [channel_size, channel_size, channel_size * 4], stage=stage_order,
                                                     block=block_order[identity_i + 1], modality='_lwir', noadd=True,
                                                     trainable=trainable)
        x_pre = Add()([x, x_input_tensor])
        x_lwir_pre = Add()([x_lwir, x_lwir_input_tensor])
        x = Activation('relu')(x_pre)
        x_lwir = Activation('relu')(x_lwir_pre)
        x_mix, x_lwir_mix = DM_aware_fusion(x, x_lwir)

    return x, x_lwir, x_mix, x_lwir_mix


def MBNetBackbone(input_tensor_rgb=None, input_tensor_lwir=None, rgb_gat=None, lwir_gat=None, trainable=False):
    img_input_rgb = input_tensor_rgb
    img_input_lwir = input_tensor_lwir
    if K.image_data_format() == 'channels_last':  # bn_axis = 3
        bn_axis = 3
    else:
        bn_axis = 1
    # illumination mechanism
    # w_n_weight, w_d_weight->used in illumination gate; illuminate_output->used for illumination loss; w_rgb->used for IAFA module
    illuminate_output, w_n_weight, w_d_weight, w_rgb = illumination_mechanism(input_tensor_rgb, trainable=trainable)

    print('Froze the first two stage layers')
    x = ZeroPadding2D((3, 3))(img_input_rgb)
    x_lwir = ZeroPadding2D((3, 3))(img_input_lwir)
    x = Convolution2D(64, (7, 7), strides=(2, 2), name='conv1', trainable=trainable)(x)
    x_lwir = Convolution2D(64, (7, 7), strides=(2, 2), name='conv1_lwir', trainable=trainable)(x_lwir)
    x = FixedBatchNormalization(axis=bn_axis, name='bn_conv1')(x)
    x_lwir = FixedBatchNormalization(axis=bn_axis, name='bn_conv1_lwir')(x_lwir)
    x = Activation('relu')(x)
    x_lwir = Activation('relu')(x_lwir)

    x = MaxPooling2D((3, 3), strides=(2, 2), padding='same')(x)
    x_lwir = MaxPooling2D((3, 3), strides=(2, 2), padding='same')(x_lwir)

    x = conv_block(x, x, 3, [64, 64, 256], stage=2, block='a', strides=(1, 1), modality='', noadd=False,
                   trainable=trainable)
    x_lwir = conv_block(x_lwir, x_lwir, 3, [64, 64, 256], stage=2, block='a', strides=(1, 1), modality='_lwir',
                        noadd=False, trainable=trainable)

    x = identity_block(x, x, 3, [64, 64, 256], stage=2, block='b', modality='', noadd=False, trainable=trainable)
    x_lwir = identity_block(x_lwir, x_lwir, 3, [64, 64, 256], stage=2, block='b', modality='_lwir', noadd=False,
                            trainable=trainable)

    stage2_rgb = identity_block(x, x, 3, [64, 64, 256], stage=2, block='c', modality='', noadd=False,
                                trainable=trainable)
    stage2_lwir = identity_block(x_lwir, x_lwir, 3, [64, 64, 256], stage=2, block='c', modality='_lwir', noadd=False,
                                 trainable=trainable)

    averpool_rgb = AveragePooling2D((3, 3), strides=(2, 2), padding='same')(stage2_rgb)
    averpool_lwir = AveragePooling2D((3, 3), strides=(2, 2), padding='same')(stage2_lwir)
    rgb_noraml = FixedBatchNormalization(axis=bn_axis, name='gat_normal_rgb')(averpool_rgb)
    lwir_normal = FixedBatchNormalization(axis=bn_axis, name='gat_normal_lwir')(averpool_lwir)

    # sacel feat  GAT
    sum_f = Lambda(lambda x: K.sum(x, axis=1, keepdims=True), output_shape=(2, 3))

    node_list_8 = Lambda(clip_feat_8)(rgb_noraml)
    lwir_node_list_8 = Lambda(clip_feat_8)(lwir_normal)
    node_fea_8 = Concatenate(1)([x for x in node_list_8])  # (8,64,81920)  #分块
    lwir_node_fea_8 = Concatenate(1)([x for x in lwir_node_list_8])  # (8,64,81920)  #分块

    rgb_gat_feat = GraphAttention(F=node_fea_8.shape[-1], F_=120, attn_heads=1, dropout_rate=0.6, activation='relu',
                                  kernel_regularizer=l2(5e-4 / 2), attn_kernel_regularizer=l2(5e-4 / 2), name='rgb_1')(
        node_fea_8)  # (8,64,81920)----->(8,64,6)
    rgb_gat_feat = Dropout(0.6)(rgb_gat_feat)
    rgb_gat_feat = GraphAttention(F=120, F_=30, attn_heads=1, dropout_rate=0.6, activation='relu',
                                  kernel_regularizer=l2(5e-4 / 2), attn_kernel_regularizer=l2(5e-4 / 2), name='rgb_2')(
        rgb_gat_feat)  # (8,64,81920)----->(8,64,6)
    rgb_gat_feat = Dropout(0.6)(rgb_gat_feat)
    rgb_gat_feat = GraphAttention(F=30, attn_heads=6, dropout_rate=0.6, activation='tanh', bias_initializer='my_init',
                                  kernel_regularizer=l2(5e-4 / 2), attn_kernel_regularizer=l2(5e-4 / 2), name='rgb_3')(
        rgb_gat_feat)  # (8,64,81920)----->(8,64,6)

    lwir_gat_feat = GraphAttention(F=lwir_node_fea_8.shape[-1], F_=120, attn_heads=1, dropout_rate=0.6,
                                   activation='relu', kernel_regularizer=l2(5e-4 / 2),
                                   attn_kernel_regularizer=l2(5e-4 / 2), name='lwir_1')(lwir_node_fea_8)
    lwir_gat_feat = Dropout(0.6)(lwir_gat_feat)
    lwir_gat_feat = GraphAttention(F=120, F_=30, attn_heads=1, dropout_rate=0.6, activation='relu',
                                   kernel_regularizer=l2(5e-4 / 2), attn_kernel_regularizer=l2(5e-4 / 2),
                                   name='lwir_2')(lwir_gat_feat)
    lwir_gat_feat = Dropout(0.6)(lwir_gat_feat)
    lwir_gat_feat = GraphAttention(F=30, attn_heads=6, dropout_rate=0.6, activation='tanh', bias_initializer='my_init',
                                   kernel_regularizer=l2(5e-4 / 2), attn_kernel_regularizer=l2(5e-4 / 2),
                                   name='lwir_3')(lwir_gat_feat)  # (8,64,81920)----->(8,64,6)

    feat_aff_m_8 = sum_f(rgb_gat_feat)  # (8,64,6)----->(8,1,6)   #相加方式
    lwir_feat_aff_m_8 = sum_f(lwir_gat_feat)  # (8,64,6)----->(8,1,6)   #相加方式

    mat_ri = Concatenate(0)([feat_aff_m_8, lwir_feat_aff_m_8])
    mat_8 = Lambda(Mat)(mat_ri)

    mat_8_w = Flatten()(mat_8)
    mat_8_w = Dense(units=1, activation='sigmoid', name='mat_8_w')(mat_8_w)

    align_lwir_feat_8 = BilinearInterpolation(stage2_lwir._keras_shape[1:3])([stage2_lwir, mat_8, mat_8_w])
    # --------------------------------

    node_list_2 = Lambda(clip_feat_2)(rgb_noraml)
    lwir_node_list_2 = Lambda(clip_feat_2)(lwir_normal)
    node_fea_2 = Concatenate(1)([x for x in node_list_2])  # (8,64,81920)  #分块
    lwir_node_fea_2 = Concatenate(1)([x for x in lwir_node_list_2])  # (8,64,81920)  #分块

    rgb_gat_feat_2 = GraphAttention(F=node_fea_2.shape[-1], F_=120, attn_heads=1, dropout_rate=0.6, activation='relu',
                                    kernel_regularizer=l2(5e-4 / 2), attn_kernel_regularizer=l2(5e-4 / 2),
                                    name='rgb_21')(node_fea_2)  # (8,64,81920)----->(8,64,6)
    rgb_gat_feat_2 = Dropout(0.6)(rgb_gat_feat_2)
    rgb_gat_feat_2 = GraphAttention(F=120, F_=30, attn_heads=1, dropout_rate=0.6, activation='relu',
                                    kernel_regularizer=l2(5e-4 / 2), attn_kernel_regularizer=l2(5e-4 / 2),
                                    name='rgb_22')(rgb_gat_feat_2)  # (8,64,81920)----->(8,64,6)
    rgb_gat_feat_2 = Dropout(0.6)(rgb_gat_feat_2)
    rgb_gat_feat_2 = GraphAttention(F=30, attn_heads=6, dropout_rate=0.6, activation='tanh', bias_initializer='my_init',
                                    kernel_regularizer=l2(5e-4 / 2), attn_kernel_regularizer=l2(5e-4 / 2),
                                    name='rgb_23')(rgb_gat_feat_2)  # (8,64,81920)----->(8,64,6)

    lwir_gat_feat_2 = GraphAttention(F=lwir_node_fea_2.shape[-1], F_=120, attn_heads=1, dropout_rate=0.6,
                                     activation='relu', kernel_regularizer=l2(5e-4 / 2),
                                     attn_kernel_regularizer=l2(5e-4 / 2), name='lwir_21')(lwir_node_fea_2)
    lwir_gat_feat_2 = Dropout(0.6)(lwir_gat_feat_2)
    lwir_gat_feat_2 = GraphAttention(F=120, F_=30, attn_heads=1, dropout_rate=0.6, activation='relu',
                                     kernel_regularizer=l2(5e-4 / 2), attn_kernel_regularizer=l2(5e-4 / 2),
                                     name='lwir_22')(lwir_gat_feat_2)
    lwir_gat_feat_2 = Dropout(0.6)(lwir_gat_feat_2)
    lwir_gat_feat_2 = GraphAttention(F=30, attn_heads=6, dropout_rate=0.6, activation='tanh',
                                     bias_initializer='my_init', kernel_regularizer=l2(5e-4 / 2),
                                     attn_kernel_regularizer=l2(5e-4 / 2), name='lwir_23')(
        lwir_gat_feat_2)  # (8,64,81920)----->(8,64,6)

    feat_aff_m_2 = sum_f(rgb_gat_feat_2)  # (8,64,6)----->(8,1,6)   #相加方式
    lwir_feat_aff_m_2 = sum_f(lwir_gat_feat_2)  # (8,64,6)----->(8,1,6)   #相加方式

    mat_ri_2 = Concatenate(0)([feat_aff_m_2, lwir_feat_aff_m_2])
    mat_2 = Lambda(Mat)(mat_ri_2)

    mat_2_w = Flatten()(mat_2)
    mat_2_w = Dense(units=1, activation='sigmoid', name='mat_2_w')(mat_2_w)

    align_lwir_feat_2 = BilinearInterpolation(stage2_lwir._keras_shape[1:3])([stage2_lwir, mat_2, mat_2_w])

    # ---------------------------------------------
    node_list_4 = Lambda(clip_feat_4)(rgb_noraml)
    lwir_node_list_4 = Lambda(clip_feat_4)(lwir_normal)
    node_fea_4 = Concatenate(1)([x for x in node_list_4])  # (8,64,81920)  #分块
    lwir_node_fea_4 = Concatenate(1)([x for x in lwir_node_list_4])  # (8,64,81920)  #分块

    rgb_gat_feat_4 = GraphAttention(F=node_fea_4.shape[-1], F_=120, attn_heads=1, dropout_rate=0.6, activation='relu',
                                    kernel_regularizer=l2(5e-4 / 2), attn_kernel_regularizer=l2(5e-4 / 2),
                                    name='rgb_31')(node_fea_4)  # (8,64,81920)----->(8,64,6)
    rgb_gat_feat_4 = Dropout(0.6)(rgb_gat_feat_4)
    rgb_gat_feat_4 = GraphAttention(F=120, F_=30, attn_heads=1, dropout_rate=0.6, activation='relu',
                                    kernel_regularizer=l2(5e-4 / 2), attn_kernel_regularizer=l2(5e-4 / 2),
                                    name='rgb_32')(rgb_gat_feat_4)  # (8,64,81920)----->(8,64,6)
    rgb_gat_feat_4 = Dropout(0.6)(rgb_gat_feat_4)
    rgb_gat_feat_4 = GraphAttention(F=30, attn_heads=6, dropout_rate=0.6, activation='tanh', bias_initializer='my_init',
                                    kernel_regularizer=l2(5e-4 / 2), attn_kernel_regularizer=l2(5e-4 / 2),
                                    name='rgb_33')(rgb_gat_feat_4)  # (8,64,81920)----->(8,64,6)

    lwir_gat_feat_4 = GraphAttention(F=lwir_node_fea_4.shape[-1], F_=120, attn_heads=1, dropout_rate=0.6,
                                     activation='relu', kernel_regularizer=l2(5e-4 / 2),
                                     attn_kernel_regularizer=l2(5e-4 / 2), name='lwir_31')(lwir_node_fea_4)
    lwir_gat_feat_4 = Dropout(0.6)(lwir_gat_feat_4)
    lwir_gat_feat_4 = GraphAttention(F=120, F_=30, attn_heads=1, dropout_rate=0.6, activation='relu',
                                     kernel_regularizer=l2(5e-4 / 2), attn_kernel_regularizer=l2(5e-4 / 2),
                                     name='lwir_32')(lwir_gat_feat_4)
    lwir_gat_feat_4 = Dropout(0.6)(lwir_gat_feat_4)
    lwir_gat_feat_4 = GraphAttention(F=30, attn_heads=6, dropout_rate=0.6, activation='tanh',
                                     bias_initializer='my_init', kernel_regularizer=l2(5e-4 / 2),
                                     attn_kernel_regularizer=l2(5e-4 / 2), name='lwir_33')(
        lwir_gat_feat_4)  # (8,64,81920)----->(8,64,6)

    feat_aff_m_4 = sum_f(rgb_gat_feat_4)  # (8,64,6)----->(8,1,6)   #相加方式
    lwir_feat_aff_m_4 = sum_f(lwir_gat_feat_4)  # (8,64,6)----->(8,1,6)   #相加方式

    mat_ri_4 = Concatenate(0)([feat_aff_m_4, lwir_feat_aff_m_4])
    mat_4 = Lambda(Mat)(mat_ri_4)

    mat_4_w = Flatten()(mat_4)
    mat_4_w = Dense(units=1, activation='sigmoid', name='mat_4_w')(mat_4_w)

    align_lwir_feat_4 = BilinearInterpolation(stage2_lwir._keras_shape[1:3])([stage2_lwir, mat_4, mat_4_w])

    feat_add = Add()([align_lwir_feat_8, align_lwir_feat_2, align_lwir_feat_4])

    print('the MBNet backbone (ResNet50 embeded with DMAF module)')
    stage3_rgb, stage3_lwir, stage3_rgb_mix, stage3_lwir_mix = ResNet_DMAF_Block(stage2_rgb, feat_add, stage2_rgb,
                                                                                 feat_add, stage_order=3,
                                                                                 identity_block_num=3, channel_size=128,
                                                                                 trainable=trainable)
    stage4_rgb, stage4_lwir, stage4_rgb_mix, stage4_lwir_mix = ResNet_DMAF_Block(stage3_rgb, stage3_lwir,
                                                                                 stage3_rgb_mix, stage3_lwir_mix,
                                                                                 stage_order=4, identity_block_num=5,
                                                                                 channel_size=256, trainable=trainable)
    stage5_rgb, stage5_lwir, stage5_rgb_mix, stage5_lwir_mix = ResNet_DMAF_Block(stage4_rgb, stage4_lwir,
                                                                                 stage4_rgb_mix, stage4_lwir_mix,
                                                                                 stage_order=5, identity_block_num=2,
                                                                                 channel_size=512, trainable=trainable)
    stage6_rgb, stage6_lwir = ResNet_DMAF_Block(stage5_rgb, stage5_lwir, stage5_rgb_mix, stage5_lwir_mix, stage_order=6,
                                                identity_block_num=0, channel_size=256, trainable=trainable)
    print('the illumination gate')
    stage3, stage3_rgb, stage3_lwir = Illumination_Gate(stage3_rgb, stage3_lwir, 512, bn_axis, w_d_weight, w_n_weight,
                                                        stage_name='stage3', trainable=trainable)
    stage4, stage4_rgb, stage4_lwir = Illumination_Gate(stage4_rgb, stage4_lwir, 1024, bn_axis, w_d_weight, w_n_weight,
                                                        stage_name='stage4', trainable=trainable)
    stage5, stage5_rgb, stage5_lwir = Illumination_Gate(stage5_rgb, stage5_lwir, 2048, bn_axis, w_d_weight, w_n_weight,
                                                        stage_name='stage5', trainable=trainable)
    stage6, stage6_rgb, stage6_lwir = Illumination_Gate(stage6_rgb, stage6_lwir, 2048, bn_axis, w_d_weight, w_n_weight,
                                                        stage_name='stage6', trainable=trainable)

    predictor_sizes = np.array([stage3._keras_shape[1:3],
                                stage4._keras_shape[1:3],
                                stage5._keras_shape[1:3],
                                np.ceil(np.array(stage5._keras_shape[1:3]) / 2)])

    return [stage3, stage3_rgb, stage3_lwir, stage4, stage4_rgb, stage4_lwir,
            stage5, stage5_rgb, stage5_lwir, stage6, stage6_rgb, stage6_lwir, w_rgb], \
        [illuminate_output], predictor_sizes

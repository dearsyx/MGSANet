import keras.backend
import tensorflow as tf
from tensorflow_probability import distributions as tfp_dis
from keras.layers import *
from .FixedBatchNormalization import FixedBatchNormalization



def reparametrize(mu, logvar):
    std_multiply = Lambda(lambda x: tf.math.exp(tf.multiply(x, 0.5)))
    re_add = Lambda(lambda x: tf.add(x[0], x[1]))

    std = std_multiply(logvar)
    re_result = re_add([std, mu])
    return re_result
#---------------------------------------ol
# def reparametrize(mu, logvar,name):
#     std_multiply = Lambda(lambda x: tf.math.exp(tf.multiply(x, 0.5)))
#     re_add = Lambda(lambda x: tf.add(tf.multiply(x[0], x[1]), x[2]))
#
#     std = std_multiply(logvar)
#     eps = Dense(6,name=name)(mu)
#     re_result = re_add([std,eps,mu])
#     return re_result
#-------------------------------------

def Mutual_info_reg(rgb_feat,depth_feat,stage,modality,trainable):

    conv_name_base = 'con_mi' + str(stage) + '_branch'
    bn_name_base = 'bn_mi' + str(stage) + '_branch'
    den_name = 'den_mi' + str(stage) + '_branch'

    rgb_feat = Convolution2D(64, (4, 4), strides=(2, 2), padding='same', name=conv_name_base + '2a', trainable=trainable)(rgb_feat)
    rgb_feat = BatchNormalization(axis=3, name=bn_name_base + '2a')(rgb_feat)
    rgb_feat = LeakyReLU()(rgb_feat)
    rgb_feat = Convolution2D(64, (4, 4), strides=(2, 2), padding='same', name=conv_name_base + '2b', trainable=trainable)(rgb_feat)

    depth_feat = Convolution2D(64, (4, 4), strides=(2, 2), padding='same', name=conv_name_base + '2a' + modality,trainable=trainable)(depth_feat)
    depth_feat = BatchNormalization(axis=3,name=bn_name_base+'2a'+modality)(depth_feat)
    depth_feat = LeakyReLU()(depth_feat)
    depth_feat = Convolution2D(64, (4, 4), strides=(2, 2), padding='same', name=conv_name_base + '2b' + modality,trainable=trainable)(depth_feat)
#---------------------------------------------------------------------------------------------------ol
    # rgb_feat = Convolution2D(64, (2, 2), padding='same', name=conv_name_base + '2a',
    #                          trainable=trainable)(rgb_feat)
    # rgb_feat = BatchNormalization(axis=3, name=bn_name_base + '2a')(rgb_feat)
    # rgb_feat = LeakyReLU()(rgb_feat)
    # rgb_feat = Convolution2D(64, (2, 2), padding='same', name=conv_name_base + '2b',
    #                          trainable=trainable)(rgb_feat)
    #
    # depth_feat = Convolution2D(64, (2, 2), padding='same', name=conv_name_base + '2a' + modality,
    #                            trainable=trainable)(depth_feat)
    # depth_feat = BatchNormalization(axis=3, name=bn_name_base + '2a' + modality)(depth_feat)
    # depth_feat = LeakyReLU()(depth_feat)
    # depth_feat = Convolution2D(64, (2, 2), padding='same', name=conv_name_base + '2b' + modality,
    #                            trainable=trainable)(depth_feat)
#---------------------------------------------------------------------------------------------------

    rgb_feat = Flatten()(rgb_feat)
    depth_feat = Flatten()(depth_feat)

    mu_rgb = Dense(6,name=den_name+'2a')(rgb_feat)
    logvar_rgb = Dense(6,name=den_name+'2b')(rgb_feat)
    mu_depth = Dense(6,name=den_name+'2a'+modality)(depth_feat)
    logvar_depth = Dense(6,name=den_name+'2b'+modality)(depth_feat)

    mu_rgb = BatchNormalization(axis=1,name=bn_name_base+'2b_m')(mu_rgb)
    mu_depth = BatchNormalization(axis=1,name=bn_name_base+'2b_m'+modality)(mu_depth)
    logvar_rgb = BatchNormalization(axis=1,name=bn_name_base+'2b_l')(logvar_rgb)
    logvar_depth = BatchNormalization(axis=1,name=bn_name_base+'2b_l'+modality)(logvar_depth)

#
    # mu_rgb = Activation('sigmoid')(mu_rgb)
    # mu_depth = Activation('sigmoid')(mu_depth)
    # logvar_rgb = Activation('sigmoid')(logvar_rgb)
    # logvar_depth = Activation('sigmoid')(logvar_depth)

    mu_rgb = Activation('tanh')(mu_rgb)
    mu_depth = Activation('tanh')(mu_depth)
    logvar_rgb = Activation('tanh')(logvar_rgb)
    logvar_depth = Activation('tanh')(logvar_depth)

    return mu_rgb,mu_depth,logvar_rgb,logvar_depth
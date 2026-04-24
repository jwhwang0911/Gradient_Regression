
# [INFO] Interface for SCENE configurations
class SCENE_CONFIG:
    def __init__(self):
        self.key = None
        self.resX = None
        self.resY = None
        self.TRAIN_SPP = None
        self.TRAIN_BACKWARD_SPP = None
        self.TARGET_SPP = None
        self.TEST_SPP = None
        self.VALID_SPP = None
        self.MAX_DEPTH = None
        
    def setSpps(self, forward, backward):
        self.TRAIN_SPP = forward
        self.TRAIN_BACKWARD_SPP = backward
        
class VEACH_AJAR(SCENE_CONFIG):
    def __init__(self):
        self.key = 'LandscapeBSDF.brdf_0.reflectance.data'
        self.resX = 1280
        self.resY = 720
        self.TRAIN_SPP = 16
        self.TRAIN_BACKWARD_SPP  = 16
        self.TARGET_SPP = 8192
        self.TEST_SPP = self.TARGET_SPP * 8
        self.VALID_SPP = 1024
        self.MAX_DEPTH = 13
        
class PLANE(SCENE_CONFIG):
    def __init__(self):
        self.key = 'plane.bsdf.alpha.data'
        self.resX = 1536
        self.resY = 1536
        self.TRAIN_SPP = 16
        self.TRAIN_BACKWARD_SPP  = 16
        self.TARGET_SPP = 8192
        self.TEST_SPP = self.TARGET_SPP * 2
        self.VALID_SPP = 1024
        self.MAX_DEPTH = 5
        
class TIRE(SCENE_CONFIG):
    def __init__(self):
        self.key = 'mat-tire.brdf_0.roughness.data'
        self.resX = 1024
        self.resY = 1024
        self.TRAIN_SPP = 16
        self.TRAIN_BACKWARD_SPP  = 16
        # self.TARGET_SPP = 512
        self.TARGET_SPP = 8192 
        self.TEST_SPP = self.TARGET_SPP
        self.VALID_SPP = 1024
        self.MAX_DEPTH = 8
        
class CURTAIN(SCENE_CONFIG):
    def __init__(self):
        self.key = 'BC_sphere.reflectance.data'
        self.resX = 1024
        self.resY = 1024
        self.TRAIN_SPP = 16
        self.TRAIN_BACKWARD_SPP  = 16
        # self.TARGET_SPP = 1024
        self.TARGET_SPP = 8192
        self.TEST_SPP = self.TARGET_SPP * 3
        self.VALID_SPP = 1024
        self.MAX_DEPTH = 64

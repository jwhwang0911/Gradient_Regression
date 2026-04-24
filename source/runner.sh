cd least_square && python setup_ls.py install
cd ..

SCENE="veach-ajar"


# python main.py --spps=32 --mask_update=True --type=sptfilter --dir=/workspace/result --scene="${SCENE}" --subdir=spatioTemp

python main.py --spps=8 --mask_update=True --type=plane --dir=/workspace/result --scene="${SCENE}" --subdir=sparse_unbiased

# # python main.py --spps=32 --mask_update=True --order=1 --type=ppoly --dir=/workspace/result --scene="${SCENE}" --subdir=wls_1_9 --window=9
# # python main.py --spps=32 --mask_update=True --order=3 --type=ppoly --dir=/workspace/result --scene="${SCENE}" --subdir=wls_3_9 --window=9
# # python main.py --spps=32 --mask_update=True --order=5 --type=ppoly --dir=/workspace/result --scene="${SCENE}" --subdir=wls_5_9 --window=9

# python main.py --spps=32 --mask_update=True --order=1 --type=ppoly --dir=/workspace/result --scene="${SCENE}" --subdir=wls_1_15 --window=15
# python main.py --spps=32 --mask_update=True --order=3 --type=ppoly --dir=/workspace/result --scene="${SCENE}" --subdir=wls_3_15 --window=15
# python main.py --spps=32 --mask_update=True --order=5 --type=ppoly --dir=/workspace/result --scene="${SCENE}" --subdir=wls_5_15 --window=15

# python main.py --spps=32 --mask_update=True --order=1 --type=ppoly --dir=/workspace/result --scene="${SCENE}" --subdir=wls_1_31 --window=31
# python main.py --spps=32 --mask_update=True --order=3 --type=ppoly --dir=/workspace/result --scene="${SCENE}" --subdir=wls_3_31 --window=31
# python main.py --spps=32 --mask_update=True --order=5 --type=ppoly --dir=/workspace/result --scene="${SCENE}" --subdir=wls_5_31 --window=31
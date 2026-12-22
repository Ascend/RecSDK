#!/bin/bash
#---------------------------------------------
# lib relate
#---------------------------------------------
# 防止set_env.sh内部存在匹配失败的管道符，先souce再设置set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# pipefail 使管道以第一个非零退出的命令的返回码作为整体返回码，
# 确保 torchx 训练失败时脚本不会因 tee 成功而误判为成功
set -eo pipefail
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
#---------------------------------------------
# train job related
#---------------------------------------------
export OMP_NUM_THREADS=12
export WORLD_SIZE=2
export ASCEND_RT_VISIBLE_DEVICES=0,1
# HCCL在NPU侧使用的通信端口动态分配
export HCCL_NPU_SOCKET_PORT_RANGE="auto"

#---------------------------------------------
# prof related
#---------------------------------------------
# 默认未开启性能数据采集模式，当ENABLE_PROF=1时,环境变量PROF_START和PROF_STEP才生效。
export ENABLE_PROF=0 # 默认不开启
export PROF_START=50 # 默认从第50步开始采集
export PROF_STEP=10  # 默认采集10步数数据

#---------------------------------------------
# train with ec
#---------------------------------------------
# 仅使用embcache模式运行模型时才支持EC，可设置USE_EC=1,DO_EC_LOCAL_UNIQUE=1其他场景环境变量不起作用。
export USE_EC=0
export DO_EC_LOCAL_UNIQUE=0

# 数据集位置，根据实际情况修改
export PREPROCESSED_DATASET="../../generate_data"

export TOTAL_TRAINING_SAMPLES=4195197692
export GLOBAL_BATCH_SIZE=16384
# 为快速验证,默认训练、测试步数分别为2000和500。如果希望按数据集全部训练,启动脚本时不传入此变量即可。
export LIMIT_TRAIN_BATCHES=2000
export LIMIT_TEST_BATCHES=500

MAX_FEATURE_NUM=40000000 # 最大的稀疏表4千万,如果卡较少自动调小，以防切分后内存不够用。
if [ "$WORLD_SIZE" -lt 4 ]; then
    export MAX_FEATURE_NUM=20000000
fi

FEATURE_NUM=$((${MAX_FEATURE_NUM} * ${WORLD_SIZE} / 8))

function run_dlrm_model(){
  torchx run -s local_cwd dist.ddp -j 1x${WORLD_SIZE} --script dlrm_main.py -- \
    --epochs 1 \
    --validation_freq_within_epoch $((TOTAL_TRAINING_SAMPLES / (GLOBAL_BATCH_SIZE * 20))) \
    --in_memory_binary_criteo_path $PREPROCESSED_DATASET \
    --batch_size $((GLOBAL_BATCH_SIZE / WORLD_SIZE)) \
    --limit_train_batches $LIMIT_TRAIN_BATCHES \
    --limit_test_batches $LIMIT_TEST_BATCHES \
    --num_embeddings_per_feature ${FEATURE_NUM},39060,17295,7424,20265,3,7122,1543,63,${FEATURE_NUM},3067956,405282,10,2209,11938,155,4,976,14,${FEATURE_NUM},${FEATURE_NUM},${FEATURE_NUM},590152,12973,108,36 \
    --embedding_dim 128 \
    --multi_hot_distribution_type uniform \
    --multi_hot_sizes=3,2,1,2,6,1,1,1,1,7,3,8,1,6,9,5,1,1,1,12,100,27,10,3,1,1 \
    --interaction_type=dcn \
    --dcn_num_layers=3 \
    --dcn_low_rank_dim=512 \
    --dense_arch_layer_sizes 512,256,128 \
    --over_arch_layer_sizes 1024,1024,512,256,1 \
    --adagrad \
    --learning_rate 0.005 \
    --pin_memory \
    --mmap_mode \
    2>&1 |tee ${model}_use_ec_${USE_EC}_$(date '+%Y%m%d_%H%M%S').log
}

# 默认使用hybrid_torchrec模式。支持取值：torchrec、hybrid_torchrec、embcache
MODES="hybrid_torchrec"

for model in "${MODES[@]}"; do
  # 重置环境变量
  export WITH_TORCHREC=0
  export WITH_HYBRID_TORCHREC=0
  export WITH_EMBCACHE=0
  # 设置当前模式
  case $model in
    "torchrec") export WITH_TORCHREC=1 ;;
    "hybrid_torchrec") export WITH_HYBRID_TORCHREC=1 ;;
    "embcache") export WITH_EMBCACHE=1 ;;
  esac
  echo "MODEL_TYPE: $model "
  run_dlrm_model # 执行模型
  sleep 5
done


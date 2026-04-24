docker build --build-arg USER_NAME="jwhwang0911" . -t mitsuba-docker

DIR=$(pwd)
docker run \
    --rm \
    -v /tmp/.X11-unix:/tmp/.X11-unix \
    -v $PWD:/host \
    -v /usr/share/nvidia:/usr/share/nvidia \
    --network=host -e NVIDIA_DRIVER_CAPABILITIES=all \
    --privileged \
    --runtime=nvidia \
    --gpus all \
    -v ${DIR}/scenes:/workspace/scenes \
    -v ${DIR}/source:/workspace/source \
    -v ${DIR}/result:/workspace/result \
    --shm-size=8G \
    -it mitsuba-docker /bin/bash



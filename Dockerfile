FROM pytorch/pytorch:2.2.1-cuda12.1-cudnn8-devel


#RUN apt-key adv --keyserver keyserver.ubuntu.com --recv-keys A4B469963BF863CC
RUN apt-get update && apt-get install -y \
    git \
    clang-11 \
    libc++-11-dev \
    libc++abi-11-dev \
    wget \
    ninja-build \
    python3-pip \
    libpng-dev \
    libjpeg-dev \
    libpython3-dev \
    build-essential \
    libssl-dev \
    llvm-11-dev \
    libopenexr-dev \
    openssl \
    cmake \
    python3-distutils && \
    rm -rf /var/lib/apt/lists/*


RUN pip install typing_extensions pyexr ipykernel nanobind matplotlib torch
RUN pip install mitsuba==3.6.4
RUN pip install drjit==1.0.5
RUN pip install --upgrade workspace

RUN echo "export CC=clang-11 export CXX=clang++-11" >> ~/.bashrc


VOLUME /workspace/scenes
VOLUME /workspace/source
VOLUME /workspace/result

WORKDIR /workspace


RUN cd /workspace
RUN git clone https://github.com/pjueon/cuda_intellisense.git
RUN python /workspace/cuda_intellisense/scripts/cuda_intellisense.py

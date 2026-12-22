# Build environment for the Linux x86_64 CryoPilot bundle.
# AlmaLinux 8 (glibc 2.28) so the result runs on RHEL/Rocky 8+ and Ubuntu 20.04+.
# Used by packaging/build_linux.sh; the repository is mounted at /src.
FROM almalinux:8

RUN dnf -y install epel-release \
    && dnf -y install gcc gcc-c++ make git patchelf ccache fftw-devel tar gzip xz findutils which \
        openssl-devel bzip2-devel libffi-devel zlib-devel xz-devel sqlite-devel libuuid-devel \
    && dnf clean all

# Python 3.13 from source: AlmaLinux 8 packages stop at 3.12. Python 3.13 is the
# first version whose ExceptionGroup.split() accepts Nuitka's compiled functions;
# 3.11 and 3.12 accept only plain Python functions, which breaks anyio's cancel
# scopes in the compiled program.
ARG PYTHON_VERSION=3.13.17
RUN curl -fsSL "https://www.python.org/ftp/python/$PYTHON_VERSION/Python-$PYTHON_VERSION.tar.xz" | tar -xJ -C /tmp \
    && cd "/tmp/Python-$PYTHON_VERSION" \
    && ./configure --prefix=/opt/python --enable-shared LDFLAGS=-Wl,-rpath,/opt/python/lib \
    && make -j"$(nproc)" \
    && make install \
    && cd / && rm -rf "/tmp/Python-$PYTHON_VERSION"

COPY requirements.lock /tmp/requirements.lock
RUN /opt/python/bin/python3.13 -m venv /opt/build \
    && /opt/build/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/build/bin/pip install --no-cache-dir -r /tmp/requirements.lock nuitka==2.8.10 zstandard

WORKDIR /src

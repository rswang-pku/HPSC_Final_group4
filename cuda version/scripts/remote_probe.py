from pathlib import Path

import paramiko


def read_server_info():
    text = Path("multiGPU/服务器信息.txt").read_text(encoding="utf-8")
    info = {}
    for line in text.splitlines():
        if "：" in line:
            key, value = line.split("：", 1)
            info[key.strip()] = value.strip()
    return info


def main():
    info = read_server_info()
    host = info["ip地址"]
    port = int(info["端口"])
    user = info["用户名"]
    password = info["密码"]
    data_path = info["数据盘路径"]

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        hostname=host,
        port=port,
        username=user,
        password=password,
        timeout=15,
        banner_timeout=15,
        auth_timeout=15,
    )

    cmd = (
        "set -e; "
        "echo HOST=$(hostname); "
        "echo USER=$(whoami); "
        f"test -d {data_path!r} && echo DATA_OK=1 || echo DATA_OK=0; "
        "nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader; "
        "(nvcc --version | tail -n 1) || true; "
        "(mpirun --version | head -n 1) || true; "
        "(which mpicxx || true); "
        "(which mpirun || true)"
    )
    stdin, stdout, stderr = client.exec_command(cmd, timeout=30)
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    rc = stdout.channel.recv_exit_status()
    print(f"RC={rc}")
    print(out)
    if err:
        print("STDERR:")
        print(err)
    client.close()


if __name__ == "__main__":
    main()

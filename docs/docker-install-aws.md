# Installing Docker on an AWS EC2 Host

For Ubuntu instances. Run these over SSH on the EC2 box, not locally.

Once Docker is installed, continue with [docker.md](docker.md) to pull and run
the image.

---

## Step 1 — Add Docker's package repository

Ubuntu's own repositories carry an outdated Docker, so install from Docker's.

```bash
sudo apt update
sudo apt install ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
```

```bash
sudo tee /etc/apt/sources.list.d/docker.sources <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF
```

```bash
sudo apt update
```

---

## Step 2 — Install the engine

```bash
sudo apt install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
```

---

## Step 3 — Verify

```bash
sudo systemctl status docker
```

```bash
sudo docker run hello-world
```

---

## Step 4 — Run docker without sudo

```bash
sudo groupadd docker
sudo usermod -aG docker $USER
```

Group membership is only picked up on login, so **log out and back in** before
this takes effect. Until then `docker` without `sudo` still fails with a
permission error on the socket.

---

## Before the app is reachable

Two things catch people out on EC2:

- **Security group.** Add an inbound rule for TCP **8501** from your IP (or
  `0.0.0.0/0` for a public demo). Without it the container runs fine and the
  page never loads.
- **Instance size.** A `t2.micro` (1 GB RAM) is tight for this image — PDF
  parsing plus the Streamlit runtime can exhaust it. `t3.small` or larger is a
  safer choice.

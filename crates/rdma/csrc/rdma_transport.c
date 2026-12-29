#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define MAX_RAILS 2
#define STRIPE_THRESHOLD (16 * 1024)
#define N_SLOTS 8

typedef struct {
    uint32_t qpn;
    uint32_t psn;
    uint32_t rkey;
    uint64_t rx_addr;
    union ibv_gid gid;
} qp_info_t;

typedef struct {
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_cq *cq;
    struct ibv_qp *qp;
    struct ibv_mr *mr_tx;
    struct ibv_mr *mr_rx;
    struct ibv_mr *mr_fwd;
    uint8_t *fwd_base;
    int gid_idx;
    qp_info_t local;
    qp_info_t remote;
    int unsignaled_wrs;
    int inflight_signaled;
} rail_t;

typedef struct fuego_rdma_peer {
    int n_rails;
    size_t max_payload;
    size_t slot_stride; // align64(max_payload + 64)
    size_t total_buf_bytes;
    uint8_t *tx_buf;    // N_SLOTS * slot_stride (4096-aligned, GPU-registerable UMA)
    uint8_t *rx_buf;    // N_SLOTS * slot_stride (4096-aligned, GPU-registerable UMA)
    rail_t rails[MAX_RAILS];
    uint64_t next_seq;
} fuego_rdma_peer_t;

static int tcp_send_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    while (n > 0) {
        ssize_t w = write(fd, p, n);
        if (w <= 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        p += w;
        n -= (size_t)w;
    }
    return 0;
}

static int tcp_recv_all(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    while (n > 0) {
        ssize_t r = read(fd, p, n);
        if (r <= 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        p += r;
        n -= (size_t)r;
    }
    return 0;
}

static int tcp_listen_and_accept(const char *bind_ip, int port) {
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) return -1;
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    if (bind_ip && bind_ip[0] != '\0') {
        inet_pton(AF_INET, bind_ip, &sa.sin_addr);
    } else {
        sa.sin_addr.s_addr = INADDR_ANY;
    }
    if (bind(lfd, (struct sockaddr *)&sa, sizeof(sa)) < 0) {
        close(lfd);
        return -1;
    }
    if (listen(lfd, 16) < 0) {
        close(lfd);
        return -1;
    }
    int cfd = accept(lfd, NULL, NULL);
    close(lfd);
    if (cfd >= 0) {
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt));
    }
    return cfd;
}

static int tcp_connect_retry(const char *peer_ip, int port, int max_retries) {
    struct sockaddr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, peer_ip, &sa.sin_addr) != 1) return -1;

    for (int i = 0; i < max_retries; ++i) {
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return -1;
        if (connect(fd, (struct sockaddr *)&sa, sizeof(sa)) == 0) {
            int opt = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt));
            return fd;
        }
        close(fd);
        usleep(50000); // 50 ms
    }
    return -1;
}

static int init_rail(
    rail_t *R, const char *dev_name, int gid_idx,
    uint8_t *tx_buf, uint8_t *rx_buf, size_t buf_bytes, uint32_t psn_seed
) {
    memset(R, 0, sizeof(*R));
    R->gid_idx = gid_idx;

    int n_dev = 0;
    struct ibv_device **devs = ibv_get_device_list(&n_dev);
    if (!devs) return -1;
    struct ibv_device *chosen = NULL;
    for (int i = 0; i < n_dev; ++i) {
        if (strcmp(ibv_get_device_name(devs[i]), dev_name) == 0) {
            chosen = devs[i];
            break;
        }
    }
    if (!chosen) {
        ibv_free_device_list(devs);
        fprintf(stderr, "[spark-rdma] RDMA device not found: %s\n", dev_name);
        return -2;
    }
    R->ctx = ibv_open_device(chosen);
    ibv_free_device_list(devs);
    if (!R->ctx) return -3;

    R->pd = ibv_alloc_pd(R->ctx);
    R->cq = ibv_create_cq(R->ctx, 512, NULL, NULL, 0);
    if (!R->pd || !R->cq) return -4;

    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    R->mr_tx = ibv_reg_mr(R->pd, tx_buf, buf_bytes, access);
    R->mr_rx = ibv_reg_mr(R->pd, rx_buf, buf_bytes, access);
    if (!R->mr_tx || !R->mr_rx) {
        fprintf(stderr, "[spark-rdma] ibv_reg_mr failed on %s: %s\n", dev_name, strerror(errno));
        return -5;
    }

    struct ibv_qp_init_attr qia;
    memset(&qia, 0, sizeof(qia));
    qia.send_cq = R->cq;
    qia.recv_cq = R->cq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = 256;
    qia.cap.max_recv_wr = 16;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 256;
    R->qp = ibv_create_qp(R->pd, &qia);
    if (!R->qp) return -6;

    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_INIT;
    attr.pkey_index = 0;
    attr.port_num = 1;
    attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    if (ibv_modify_qp(R->qp, &attr,
            IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) {
        return -7;
    }

    if (ibv_query_gid(R->ctx, 1, gid_idx, &R->local.gid)) return -8;
    R->local.qpn = R->qp->qp_num;
    R->local.psn = psn_seed;
    R->local.rkey = R->mr_rx->rkey;
    R->local.rx_addr = (uint64_t)(uintptr_t)rx_buf;
    return 0;
}

static int connect_rail(rail_t *R) {
    struct ibv_qp_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = IBV_MTU_4096;
    attr.dest_qp_num = R->remote.qpn;
    attr.rq_psn = R->remote.psn;
    attr.max_dest_rd_atomic = 1;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 1;
    attr.ah_attr.port_num = 1;
    attr.ah_attr.grh.dgid = R->remote.gid;
    attr.ah_attr.grh.sgid_index = R->gid_idx;
    attr.ah_attr.grh.hop_limit = 64;
    if (ibv_modify_qp(R->qp, &attr,
            IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
            IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER)) {
        fprintf(stderr, "[spark-rdma] modify_qp RTR failed: %s\n", strerror(errno));
        return -1;
    }

    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTS;
    attr.timeout = 14;
    attr.retry_cnt = 7;
    attr.rnr_retry = 7;
    attr.sq_psn = R->local.psn;
    attr.max_rd_atomic = 1;
    if (ibv_modify_qp(R->qp, &attr,
            IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
            IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC)) {
        fprintf(stderr, "[spark-rdma] modify_qp RTS failed: %s\n", strerror(errno));
        return -2;
    }
    return 0;
}

static inline void drain_one_cq(rail_t *R) {
    struct ibv_wc wc;
    while (ibv_poll_cq(R->cq, 1, &wc) == 0) {
#if defined(__aarch64__)
        __asm__ volatile("yield");
#endif
    }
    if (wc.status != IBV_WC_SUCCESS) {
        fprintf(stderr, "[spark-rdma] WC error: %s (vendor=0x%x)\n",
                ibv_wc_status_str(wc.status), wc.vendor_err);
        exit(1);
    }
    R->inflight_signaled--;
}

static inline int post_chunk_and_flag_lkey(
    rail_t *R,
    uint8_t *local_payload, uint32_t payload_lkey, uint64_t remote_payload, size_t payload_len,
    uint64_t *local_flag_ptr, uint64_t remote_flag_addr, uint64_t seq
) {
    // Keep SQ comfortably bounded: signal every 16th write pair, drain previous before next signaled
    int need_signal = (R->unsignaled_wrs >= 30);
    if (need_signal && R->inflight_signaled > 0) {
        drain_one_cq(R);
    }

    *local_flag_ptr = seq;

    struct ibv_sge sge_data;
    sge_data.addr = (uint64_t)(uintptr_t)local_payload;
    sge_data.length = (uint32_t)payload_len;
    sge_data.lkey = payload_lkey;

    struct ibv_sge sge_flag;
    sge_flag.addr = (uint64_t)(uintptr_t)local_flag_ptr;
    sge_flag.length = 8;
    sge_flag.lkey = R->mr_tx->lkey;

    struct ibv_send_wr wr[2], *bad = NULL;
    memset(wr, 0, sizeof(wr));

    wr[0].wr_id = seq * 2;
    wr[0].next = &wr[1];
    wr[0].sg_list = &sge_data;
    wr[0].num_sge = 1;
    wr[0].opcode = IBV_WR_RDMA_WRITE;
    wr[0].send_flags = (payload_len <= 256) ? IBV_SEND_INLINE : 0;
    wr[0].wr.rdma.remote_addr = remote_payload;
    wr[0].wr.rdma.rkey = R->remote.rkey;

    wr[1].wr_id = seq * 2 + 1;
    wr[1].next = NULL;
    wr[1].sg_list = &sge_flag;
    wr[1].num_sge = 1;
    wr[1].opcode = IBV_WR_RDMA_WRITE;
    wr[1].send_flags = IBV_SEND_INLINE | (need_signal ? IBV_SEND_SIGNALED : 0);
    wr[1].wr.rdma.remote_addr = remote_flag_addr;
    wr[1].wr.rdma.rkey = R->remote.rkey;

    int rc = ibv_post_send(R->qp, payload_len ? &wr[0] : &wr[1], &bad);
    if (rc != 0) {
        fprintf(stderr, "[spark-rdma] ibv_post_send failed rc=%d errno=%d\n", rc, errno);
        return rc;
    }

    if (need_signal) {
        R->unsignaled_wrs = 0;
        R->inflight_signaled++;
    } else {
        R->unsignaled_wrs += payload_len ? 2 : 1;
    }
    return 0;
}

static inline int post_chunk_and_flag(
    rail_t *R,
    uint8_t *local_payload, uint64_t remote_payload, size_t payload_len,
    uint64_t *local_flag_ptr, uint64_t remote_flag_addr, uint64_t seq
) {
    return post_chunk_and_flag_lkey(
        R, local_payload, R->mr_tx->lkey, remote_payload, payload_len,
        local_flag_ptr, remote_flag_addr, seq
    );
}

fuego_rdma_peer_t *fuego_rdma_peer_connect(
    int is_server,
    const char *addr_ip,
    int port,
    int n_rails,
    const char *dev0, int gid0,
    const char *dev1, int gid1,
    size_t max_payload_bytes
) {
    if (n_rails < 1 || n_rails > MAX_RAILS) return NULL;
    fuego_rdma_peer_t *P = (fuego_rdma_peer_t *)calloc(1, sizeof(fuego_rdma_peer_t));
    if (!P) return NULL;

    P->n_rails = n_rails;
    P->max_payload = (max_payload_bytes + 63ULL) & ~63ULL;
    P->slot_stride = (P->max_payload + 128ULL + 63ULL) & ~63ULL;
    P->total_buf_bytes = (size_t)N_SLOTS * P->slot_stride;
    P->next_seq = 1;

    if (posix_memalign((void **)&P->tx_buf, 4096, P->total_buf_bytes) != 0 ||
        posix_memalign((void **)&P->rx_buf, 4096, P->total_buf_bytes) != 0) {
        free(P);
        return NULL;
    }
    memset(P->tx_buf, 0, P->total_buf_bytes);
    memset(P->rx_buf, 0, P->total_buf_bytes);

    if (init_rail(&P->rails[0], dev0, gid0, P->tx_buf, P->rx_buf, P->total_buf_bytes, 1001 + is_server * 13) != 0) {
        free(P->tx_buf); free(P->rx_buf); free(P);
        return NULL;
    }
    if (n_rails == 2) {
        if (init_rail(&P->rails[1], dev1, gid1, P->tx_buf, P->rx_buf, P->total_buf_bytes, 2001 + is_server * 13) != 0) {
            free(P->tx_buf); free(P->rx_buf); free(P);
            return NULL;
        }
    }

    int fd = is_server ? tcp_listen_and_accept(addr_ip, port) : tcp_connect_retry(addr_ip, port, 400);
    if (fd < 0) {
        fprintf(stderr, "[spark-rdma] TCP rendezvous failed (%s, port=%d; address not shown)\n",
                is_server ? "server" : "client", port);
        free(P->tx_buf); free(P->rx_buf); free(P);
        return NULL;
    }

    qp_info_t my_info[MAX_RAILS], peer_info[MAX_RAILS];
    memset(my_info, 0, sizeof(my_info));
    memset(peer_info, 0, sizeof(peer_info));
    for (int r = 0; r < n_rails; ++r) my_info[r] = P->rails[r].local;

    if (is_server) {
        if (tcp_recv_all(fd, peer_info, sizeof(peer_info)) != 0 ||
            tcp_send_all(fd, my_info, sizeof(my_info)) != 0) {
            close(fd);
            return NULL;
        }
    } else {
        if (tcp_send_all(fd, my_info, sizeof(my_info)) != 0 ||
            tcp_recv_all(fd, peer_info, sizeof(peer_info)) != 0) {
            close(fd);
            return NULL;
        }
    }

    for (int r = 0; r < n_rails; ++r) {
        P->rails[r].remote = peer_info[r];
        if (connect_rail(&P->rails[r]) != 0) {
            close(fd);
            return NULL;
        }
    }

    // Final TCP barrier so both sides are in RTS before any RDMA_WRITE
    uint8_t ready = 0x5A, peer_ready = 0;
    if (is_server) {
        if (tcp_recv_all(fd, &peer_ready, 1) != 0 || tcp_send_all(fd, &ready, 1) != 0) {
            close(fd);
            return NULL;
        }
    } else {
        if (tcp_send_all(fd, &ready, 1) != 0 || tcp_recv_all(fd, &peer_ready, 1) != 0) {
            close(fd);
            return NULL;
        }
    }
    close(fd);
    return P;
}

void *fuego_rdma_peer_tx_base(fuego_rdma_peer_t *P) { return P->tx_buf; }
void *fuego_rdma_peer_rx_base(fuego_rdma_peer_t *P) { return P->rx_buf; }
size_t fuego_rdma_peer_total_bytes(fuego_rdma_peer_t *P) { return P->total_buf_bytes; }

void *fuego_rdma_peer_tx_slot(fuego_rdma_peer_t *P, int slot) {
    return P->tx_buf + (size_t)(slot & (N_SLOTS - 1)) * P->slot_stride;
}

void *fuego_rdma_peer_rx_slot(fuego_rdma_peer_t *P, int slot) {
    return P->rx_buf + (size_t)(slot & (N_SLOTS - 1)) * P->slot_stride;
}

int fuego_rdma_peer_write(fuego_rdma_peer_t *P, int slot, size_t payload_bytes, uint64_t seq) {
    int s = slot & (N_SLOTS - 1);
    size_t slot_off = (size_t)s * P->slot_stride;
    uint8_t *tx = P->tx_buf + slot_off;
    uint64_t *flag0 = (uint64_t *)(tx + P->max_payload);
    uint64_t *flag1 = (uint64_t *)(tx + P->max_payload + 8);

    if (P->n_rails == 2 && payload_bytes >= STRIPE_THRESHOLD) {
        size_t half0 = ((payload_bytes / 2) + 63ULL) & ~63ULL;
        if (half0 > payload_bytes) half0 = payload_bytes;
        size_t half1 = payload_bytes - half0;

        int rc = post_chunk_and_flag(
            &P->rails[0],
            tx, P->rails[0].remote.rx_addr + slot_off, half0,
            flag0, P->rails[0].remote.rx_addr + slot_off + P->max_payload, seq
        );
        if (rc != 0) return rc;
        if (half1 > 0) {
            rc = post_chunk_and_flag(
                &P->rails[1],
                tx + half0, P->rails[1].remote.rx_addr + slot_off + half0, half1,
                flag1, P->rails[1].remote.rx_addr + slot_off + P->max_payload + 8, seq
            );
            if (rc != 0) return rc;
        }
        return 0;
    } else {
        return post_chunk_and_flag(
            &P->rails[0],
            tx, P->rails[0].remote.rx_addr + slot_off, payload_bytes,
            flag0, P->rails[0].remote.rx_addr + slot_off + P->max_payload, seq
        );
    }
}

// Separate from slot 5's payload (used by the Engram relay) and rail flags.
static inline size_t reuse_flag_offset(const fuego_rdma_peer_t *P) {
    return 5 * P->slot_stride + P->max_payload + 16;
}

int fuego_rdma_peer_signal_reuse(fuego_rdma_peer_t *P, uint64_t seq) {
    size_t off = reuse_flag_offset(P);
    return post_chunk_and_flag(&P->rails[0], NULL, 0, 0,
        (uint64_t *)(P->tx_buf + off), P->rails[0].remote.rx_addr + off, seq);
}

void fuego_rdma_peer_wait_reuse(fuego_rdma_peer_t *P, uint64_t seq) {
    volatile uint64_t *flag = (volatile uint64_t *)(P->rx_buf + reuse_flag_offset(P));
    while (__atomic_load_n(flag, __ATOMIC_ACQUIRE) < seq) {
#if defined(__aarch64__)
        __asm__ volatile("yield");
#endif
    }
}

void fuego_rdma_peer_wait(fuego_rdma_peer_t *P, int slot, size_t payload_bytes, uint64_t seq) {
    int s = slot & (N_SLOTS - 1);
    size_t slot_off = (size_t)s * P->slot_stride;
    uint8_t *rx = P->rx_buf + slot_off;
    volatile uint64_t *flag0 = (volatile uint64_t *)(rx + P->max_payload);
    volatile uint64_t *flag1 = (volatile uint64_t *)(rx + P->max_payload + 8);

    while (__atomic_load_n(flag0, __ATOMIC_ACQUIRE) < seq) {
#if defined(__aarch64__)
        __asm__ volatile("yield");
#endif
    }
    if (P->n_rails == 2 && payload_bytes >= STRIPE_THRESHOLD) {
        while (__atomic_load_n(flag1, __ATOMIC_ACQUIRE) < seq) {
#if defined(__aarch64__)
            __asm__ volatile("yield");
#endif
        }
    }
}

int fuego_rdma_peer_write_sub(
    fuego_rdma_peer_t *P, int slot, size_t offset, size_t len, uint64_t seq
) {
    int s = slot & (N_SLOTS - 1);
    size_t slot_off = (size_t)s * P->slot_stride;
    uint8_t *tx = P->tx_buf + slot_off;
    uint64_t *flag0 = (uint64_t *)(tx + P->max_payload);
    uint64_t *flag1 = (uint64_t *)(tx + P->max_payload + 8);

    if (P->n_rails == 2 && len >= STRIPE_THRESHOLD) {
        size_t half0 = ((len / 2) + 63ULL) & ~63ULL;
        if (half0 > len) half0 = len;
        size_t half1 = len - half0;

        int rc = post_chunk_and_flag(
            &P->rails[0],
            tx + offset, P->rails[0].remote.rx_addr + slot_off + offset, half0,
            flag0, P->rails[0].remote.rx_addr + slot_off + P->max_payload, seq
        );
        if (rc != 0) return rc;
        if (half1 > 0) {
            rc = post_chunk_and_flag(
                &P->rails[1],
                tx + offset + half0, P->rails[1].remote.rx_addr + slot_off + offset + half0, half1,
                flag1, P->rails[1].remote.rx_addr + slot_off + P->max_payload + 8, seq
            );
            if (rc != 0) return rc;
        }
        return 0;
    } else {
        return post_chunk_and_flag(
            &P->rails[0],
            tx + offset, P->rails[0].remote.rx_addr + slot_off + offset, len,
            flag0, P->rails[0].remote.rx_addr + slot_off + P->max_payload, seq
        );
    }
}

int fuego_rdma_peer_poll(fuego_rdma_peer_t *P, int slot, int expect_striped, uint64_t seq) {
    int s = slot & (N_SLOTS - 1);
    size_t slot_off = (size_t)s * P->slot_stride;
    uint8_t *rx = P->rx_buf + slot_off;
    volatile uint64_t *flag0 = (volatile uint64_t *)(rx + P->max_payload);
    volatile uint64_t *flag1 = (volatile uint64_t *)(rx + P->max_payload + 8);
    if (__atomic_load_n(flag0, __ATOMIC_ACQUIRE) < seq) return 0;
    if (expect_striped && P->n_rails == 2) {
        if (__atomic_load_n(flag1, __ATOMIC_ACQUIRE) < seq) return 0;
    }
    return 1;
}

int fuego_rdma_peer_register_fwd(fuego_rdma_peer_t *dst, fuego_rdma_peer_t *src) {
    if (!dst || !src) return -1;
    int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
    for (int r = 0; r < dst->n_rails; ++r) {
        rail_t *R = &dst->rails[r];
        if (R->mr_fwd) {
            if (R->fwd_base == src->rx_buf) continue;
            ibv_dereg_mr(R->mr_fwd);
            R->mr_fwd = NULL;
            R->fwd_base = NULL;
        }
        R->mr_fwd = ibv_reg_mr(R->pd, src->rx_buf, src->total_buf_bytes, access);
        if (!R->mr_fwd) {
            fprintf(stderr, "[spark-rdma] ibv_reg_mr fwd failed: %s\n", strerror(errno));
            return -2;
        }
        R->fwd_base = src->rx_buf;
    }
    return 0;
}

int fuego_rdma_peer_write_fwd(
    fuego_rdma_peer_t *dst, int dst_slot,
    fuego_rdma_peer_t *src, int src_slot,
    size_t payload_bytes, uint64_t seq
) {
    int ds = dst_slot & (N_SLOTS - 1);
    int ss = src_slot & (N_SLOTS - 1);
    size_t dst_off = (size_t)ds * dst->slot_stride;
    size_t src_off = (size_t)ss * src->slot_stride;
    uint8_t *tx_flag_base = dst->tx_buf + dst_off;
    uint64_t *flag0 = (uint64_t *)(tx_flag_base + dst->max_payload);
    uint64_t *flag1 = (uint64_t *)(tx_flag_base + dst->max_payload + 8);
    uint8_t *src_ptr = src->rx_buf + src_off;

    if (!dst->rails[0].mr_fwd || dst->rails[0].fwd_base != src->rx_buf) {
        memcpy(dst->tx_buf + dst_off, src_ptr, payload_bytes);
        return fuego_rdma_peer_write(dst, dst_slot, payload_bytes, seq);
    }

    if (dst->n_rails == 2 && payload_bytes >= STRIPE_THRESHOLD) {
        size_t half0 = ((payload_bytes / 2) + 63ULL) & ~63ULL;
        if (half0 > payload_bytes) half0 = payload_bytes;
        size_t half1 = payload_bytes - half0;

        int rc = post_chunk_and_flag_lkey(
            &dst->rails[0],
            src_ptr, dst->rails[0].mr_fwd->lkey, dst->rails[0].remote.rx_addr + dst_off, half0,
            flag0, dst->rails[0].remote.rx_addr + dst_off + dst->max_payload, seq
        );
        if (rc != 0) return rc;
        if (half1 > 0) {
            rc = post_chunk_and_flag_lkey(
                &dst->rails[1],
                src_ptr + half0, dst->rails[1].mr_fwd->lkey, dst->rails[1].remote.rx_addr + dst_off + half0, half1,
                flag1, dst->rails[1].remote.rx_addr + dst_off + dst->max_payload + 8, seq
            );
            if (rc != 0) return rc;
        }
        return 0;
    } else {
        return post_chunk_and_flag_lkey(
            &dst->rails[0],
            src_ptr, dst->rails[0].mr_fwd->lkey, dst->rails[0].remote.rx_addr + dst_off, payload_bytes,
            flag0, dst->rails[0].remote.rx_addr + dst_off + dst->max_payload, seq
        );
    }
}

void fuego_rdma_peer_destroy(fuego_rdma_peer_t *P) {
    if (!P) return;
    for (int r = 0; r < P->n_rails; ++r) {
        rail_t *R = &P->rails[r];
        if (R->qp) ibv_destroy_qp(R->qp);
        if (R->mr_fwd) ibv_dereg_mr(R->mr_fwd);
        if (R->mr_tx) ibv_dereg_mr(R->mr_tx);
        if (R->mr_rx) ibv_dereg_mr(R->mr_rx);
        if (R->cq) ibv_destroy_cq(R->cq);
        if (R->pd) ibv_dealloc_pd(R->pd);
        if (R->ctx) ibv_close_device(R->ctx);
    }
    free(P->tx_buf);
    free(P->rx_buf);
    free(P);
}

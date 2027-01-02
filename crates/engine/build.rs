fn main() {
    for entry in ["connect", "destroy", "tx_slot", "rx_slot", "write", "poll"] {
        println!("cargo:rustc-link-arg-tests=-Wl,--wrap=fuego_rdma_peer_{entry}");
    }
}

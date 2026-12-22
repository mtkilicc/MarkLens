fn main() {
    if let Some(code) = marklens_lib::cli::try_run_cli() {
        std::process::exit(code);
    }
    marklens_lib::cli::print_help();
}

use clap::Parser;

#[derive(Debug, Parser)]
#[command(name = "syptui", version, about = "SortYourPapers terminal interface")]
struct SyptuiCli {
    #[arg(long)]
    debug: bool,

    #[arg(long)]
    debug_tui: bool,
}

#[tokio::main]
async fn main() {
    let cli = SyptuiCli::parse();

    if let Err(err) = syptui::tui::run(cli.debug_tui, cli.debug).await {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::SyptuiCli;

    #[test]
    fn parses_logic_debug_flag_separately_from_debug_tui() {
        let cli = SyptuiCli::parse_from(["syptui", "--debug"]);

        assert!(cli.debug);
        assert!(!cli.debug_tui);
    }

    #[test]
    fn parses_debug_tui_without_enabling_logic_debug() {
        let cli = SyptuiCli::parse_from(["syptui", "--debug-tui"]);

        assert!(!cli.debug);
        assert!(cli.debug_tui);
    }
}

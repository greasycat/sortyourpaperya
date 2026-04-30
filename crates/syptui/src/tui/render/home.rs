use ratatui::{
    layout::{Alignment, Constraint, Direction, Layout, Rect},
    prelude::{Frame, Modifier, Span, Style},
    widgets::{Block, Borders, Paragraph},
};

use crate::tui::{app::App, model::HomeAction, theme::ThemePalette};

impl App {
    pub(super) fn draw_home(&self, frame: &mut Frame, area: Rect) {
        frame.render_widget(Block::default().style(self.theme.panel_style()), area);
        let actions = self.home_actions();
        self.draw_home_overview(frame, area, &actions);
    }

    fn draw_home_overview(&self, frame: &mut Frame, area: Rect, actions: &[HomeAction]) {
        let card_count = actions.len();
        let constraints =
            std::iter::repeat_n(Constraint::Length(3), card_count).collect::<Vec<_>>();
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints(constraints)
            .split(area);

        for (index, action) in actions.iter().enumerate() {
            let Some(row) = rows.get(index).copied() else {
                break;
            };
            render_home_overview_card(frame, row, *action, index == self.home_index, self.theme);
        }
    }
}

fn render_home_overview_card(
    frame: &mut Frame,
    area: Rect,
    action: HomeAction,
    focused: bool,
    theme: ThemePalette,
) {
    let title = action.label();
    let description = match action {
        HomeAction::CategorizePureLlm => "Run taxonomy and placement with LLM-only assistance.",
        HomeAction::CategorizeEmbeddingAssisted => {
            "Build taxonomy from embeddings, clustering, and keyword tags."
        }
        HomeAction::ExtractText => "Preview raw and LLM-ready text for selected PDFs.",
        HomeAction::Sessions => "Resume, rerun, inspect, remove, or clear saved runs.",
        HomeAction::Quit => "Exit after confirmation.",
    };
    if !focused {
        render_unselected_home_overview_card(frame, area, title, description, theme);
        return;
    }

    let border_style = Style::default()
        .fg(theme.info)
        .bg(theme.panel_bg)
        .add_modifier(Modifier::BOLD);
    let block = Block::default()
        .title(Span::styled(title, theme.panel_style()))
        .borders(Borders::ALL)
        .style(theme.panel_style())
        .border_style(border_style);
    let content = Paragraph::new(description)
        .alignment(Alignment::Right)
        .style(theme.panel_style())
        .block(block);
    frame.render_widget(content, area);
}

fn render_unselected_home_overview_card(
    frame: &mut Frame,
    area: Rect,
    title: &str,
    description: &str,
    theme: ThemePalette,
) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(0),
        ])
        .split(area);
    let title = Paragraph::new(title).style(theme.panel_style());
    let description = Paragraph::new(description)
        .alignment(Alignment::Right)
        .style(theme.panel_style());

    frame.render_widget(title, rows[0]);
    frame.render_widget(description, rows[1]);
}

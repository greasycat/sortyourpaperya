use ratatui::{
    layout::{Constraint, Direction, Layout, Rect},
    prelude::{Frame, Line, Modifier, Span, Style},
    widgets::{Block, Borders, ListItem, Paragraph},
};

use super::STACKED_SCREEN_WIDTH;
use crate::tui::{
    app::App, model::HomeAction, theme::ThemePalette, ui_widgets::render_selectable_list,
};

impl App {
    pub(super) fn draw_home(&self, frame: &mut Frame, area: Rect) {
        let chunks = if area.width < STACKED_SCREEN_WIDTH {
            Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(9), Constraint::Min(0)])
                .split(area)
        } else {
            Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(35), Constraint::Percentage(65)])
                .split(area)
        };

        let actions = self.home_actions();
        let menu_items = actions
            .iter()
            .map(|item| ListItem::new(item.label()))
            .collect::<Vec<_>>();
        render_selectable_list(
            frame,
            chunks[0],
            self.theme.block("Actions"),
            menu_items,
            Some(self.home_index),
            self.theme,
        );

        self.draw_home_overview(frame, chunks[1], &actions);
    }

    fn draw_home_overview(&self, frame: &mut Frame, area: Rect, actions: &[HomeAction]) {
        let card_count = actions.len();
        let constraints = std::iter::once(Constraint::Length(1))
            .chain(std::iter::repeat_n(Constraint::Length(3), card_count))
            .collect::<Vec<_>>();
        let rows = Layout::default()
            .direction(Direction::Vertical)
            .constraints(constraints)
            .split(area);

        let title = Paragraph::new(Line::from(vec![Span::styled(
            "Overview",
            Style::default()
                .fg(self.theme.panel_fg)
                .bg(self.theme.app_bg)
                .add_modifier(Modifier::BOLD),
        )]))
        .style(self.theme.app_style());
        frame.render_widget(title, rows[0]);

        for (index, action) in actions.iter().enumerate() {
            let Some(row) = rows.get(index + 1).copied() else {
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
    let border_style = if focused {
        Style::default()
            .fg(theme.focus_border)
            .bg(theme.panel_bg)
            .add_modifier(Modifier::BOLD)
    } else {
        theme.border_style()
    };
    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .style(theme.panel_style())
        .border_style(border_style);
    let content = Paragraph::new(description)
        .style(theme.panel_style())
        .block(block);
    frame.render_widget(content, area);
}

use ratatui::{
    layout::{Alignment, Constraint, Direction, Layout, Rect},
    prelude::{Frame, Style},
    widgets::{Block, Paragraph},
};

use crate::tui::{app::App, model::HomeAction, theme::ThemePalette};

const HOME_CARD_HORIZONTAL_PADDING: u16 = 2;

impl App {
    pub(super) fn draw_home(&self, frame: &mut Frame, area: Rect) {
        frame.render_widget(Block::default().style(self.theme.panel_style()), area);
        let actions = self.home_actions();
        let container = self.theme.block("");
        let content_area = container.inner(area);
        frame.render_widget(container, area);
        self.draw_home_overview(frame, content_area, &actions);
    }

    fn draw_home_overview(&self, frame: &mut Frame, area: Rect, actions: &[HomeAction]) {
        let card_count = actions.len();
        let constraints =
            std::iter::repeat_n(Constraint::Length(4), card_count).collect::<Vec<_>>();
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
        HomeAction::CategorizePureLlm => HomeDescription {
            summary: "Run taxonomy and placement with LLM-only assistance.",
            recommendation: Some("Recommended for a limited number of papers."),
        },
        HomeAction::CategorizeEmbeddingAssisted => HomeDescription {
            summary: "Run PDF scan/extract with embedding-guided taxonomy and placement.",
            recommendation: Some("Recommended for more than 20 papers."),
        },
        HomeAction::Sessions => HomeDescription {
            summary: "Resume, rerun, inspect, remove, or clear saved runs.",
            recommendation: None,
        },
        HomeAction::Quit => HomeDescription {
            summary: "Exit after confirmation.",
            recommendation: None,
        },
    };
    let style = if focused {
        theme.selected_style()
    } else {
        theme.panel_style()
    };
    render_home_overview_rows(frame, area, title, description, style);
}

fn render_home_overview_rows(
    frame: &mut Frame,
    area: Rect,
    title: &str,
    description: HomeDescription,
    style: Style,
) {
    let content_area = padded_home_card_area(area);
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(0),
        ])
        .split(content_area);
    let title = Paragraph::new(title).style(style);
    let summary = Paragraph::new(description.summary)
        .alignment(Alignment::Right)
        .style(style);

    frame.render_widget(title, rows[0]);
    frame.render_widget(summary, rows[1]);
    if let Some(recommendation) = description.recommendation {
        let recommendation = Paragraph::new(recommendation)
            .alignment(Alignment::Right)
            .style(style);
        frame.render_widget(recommendation, rows[2]);
    }
}

fn padded_home_card_area(area: Rect) -> Rect {
    Rect {
        x: area.x.saturating_add(HOME_CARD_HORIZONTAL_PADDING),
        y: area.y,
        width: area
            .width
            .saturating_sub(HOME_CARD_HORIZONTAL_PADDING.saturating_mul(2)),
        height: area.height,
    }
}

#[derive(Clone, Copy)]
struct HomeDescription {
    summary: &'static str,
    recommendation: Option<&'static str>,
}

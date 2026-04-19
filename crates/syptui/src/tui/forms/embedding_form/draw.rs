use ratatui::{
    layout::{Constraint, Direction, Layout, Rect},
    prelude::{Color, Frame, Line, Modifier, Span, Style},
    widgets::{ListItem, Paragraph, Wrap},
};

use crate::tui::{
    forms::{embedding_field_help, embedding_field_label, linkage_label, provider_label},
    theme::ThemePalette,
    ui_widgets::{render_selectable_list, stylized_body_line},
};

use super::{
    state::{EmbeddingGenreTreeForm, EmbeddingGenreTreeFormAnalysis},
    validation::{api_key_summary, display_path_line, summarize_issue},
};

impl EmbeddingGenreTreeForm {
    pub(crate) fn draw(&self, frame: &mut Frame, area: Rect, theme: ThemePalette) {
        let analysis = self.analysis();
        let (chunks, side_chunks) = if area.width < 140 {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Percentage(58), Constraint::Percentage(42)])
                .split(area);
            let side_chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Percentage(54), Constraint::Percentage(46)])
                .split(chunks[1]);
            (chunks, side_chunks)
        } else {
            let chunks = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(64), Constraint::Percentage(36)])
                .split(area);
            let side_chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Percentage(56), Constraint::Percentage(44)])
                .split(chunks[1]);
            (chunks, side_chunks)
        };

        self.draw_workspace(frame, chunks[0], &analysis, theme);
        self.draw_summary(frame, side_chunks[0], &analysis, theme);
        self.draw_selected_field(frame, side_chunks[1], &analysis, theme);
    }

    fn draw_workspace(
        &self,
        frame: &mut Frame,
        area: Rect,
        analysis: &EmbeddingGenreTreeFormAnalysis,
        theme: ThemePalette,
    ) {
        let outer = theme.block(self.panel_label());
        let inner = outer.inner(area);
        frame.render_widget(outer, area);
        if inner.width == 0 || inner.height == 0 {
            return;
        }

        let chunks = if inner.width < 120 {
            Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Percentage(34),
                    Constraint::Percentage(33),
                    Constraint::Percentage(33),
                ])
                .split(inner)
        } else {
            Layout::default()
                .direction(Direction::Horizontal)
                .constraints([
                    Constraint::Percentage(34),
                    Constraint::Percentage(33),
                    Constraint::Percentage(33),
                ])
                .split(inner)
        };

        const COLUMN_SECTIONS: [[(&str, &[usize]); 3]; 3] = [
            [
                ("Reference", &[0, 1]),
                ("Runtime", &[2]),
                ("UMAP", &[13, 14]),
            ],
            [
                ("Embedding", &[3, 4, 5, 6, 7]),
                ("Genre Model", &[8, 9, 10, 11, 12]),
                ("", &[]),
            ],
            [
                ("Agglomerative", &[15, 16, 17]),
                ("Tags", &[18, 19, 20]),
                (
                    "Output",
                    &[21, 22, 23, EmbeddingGenreTreeForm::RUN_BUTTON_INDEX],
                ),
            ],
        ];

        for (column, sections) in chunks.iter().zip(COLUMN_SECTIONS.iter()) {
            self.draw_column(frame, *column, sections, analysis, theme);
        }
    }

    fn draw_summary(
        &self,
        frame: &mut Frame,
        area: Rect,
        analysis: &EmbeddingGenreTreeFormAnalysis,
        theme: ThemePalette,
    ) {
        let (infos, warnings, errors) = analysis.issue_counts();
        let readiness_color = if errors > 0 {
            theme.error
        } else if warnings > 0 {
            theme.warning
        } else {
            theme.success
        };
        let move_root = analysis
            .request
            .as_ref()
            .map(|request| request.config.output.display().to_string())
            .unwrap_or_else(|| "<pending validation>".to_string());
        let mut lines = vec![
            Line::from(vec![
                badge_span("STATUS", readiness_color),
                Span::raw(" "),
                Span::styled(
                    analysis.readiness_text(),
                    Style::default()
                        .fg(readiness_color)
                        .bg(theme.panel_bg)
                        .add_modifier(Modifier::BOLD),
                ),
            ]),
            Line::from(vec![
                badge_span("RUST EXP", theme.info),
                Span::raw(" "),
                badge_span(&format!("{errors} ERR"), theme.error),
                Span::raw(" "),
                badge_span(&format!("{warnings} WARN"), theme.warning),
                Span::raw(" "),
                badge_span(&format!("{infos} NOTE"), theme.info),
            ]),
            Line::from(""),
            section_header_line("Reference", theme.info),
            labeled_value_line(
                "Manifest",
                &display_path_line(&self.reference_manifest_path),
                theme.info,
                theme.panel_fg,
            ),
            labeled_value_line(
                "Output",
                &display_path_line(&self.destination_display_value()),
                theme.info,
                theme.panel_fg,
            ),
            labeled_value_line("Moves", &move_root, theme.info, theme.panel_fg),
            labeled_value_line(
                "Workers",
                self.pdf_extract_workers.trim(),
                theme.info,
                theme.panel_fg,
            ),
            Line::from(""),
            section_header_line("Models", theme.accent),
            labeled_value_line(
                "Embed",
                &format!(
                    "{} / {}",
                    provider_label(self.embedding_provider),
                    if self.embedding_model.trim().is_empty() {
                        "<missing>"
                    } else {
                        self.embedding_model.trim()
                    }
                ),
                theme.accent,
                theme.panel_fg,
            ),
            labeled_value_line(
                "Genre",
                &format!(
                    "{} / {}",
                    provider_label(self.genre_provider),
                    if self.genre_model.trim().is_empty() {
                        "<missing>"
                    } else {
                        self.genre_model.trim()
                    }
                ),
                theme.accent,
                theme.panel_fg,
            ),
            labeled_value_line(
                "Auth",
                &format!(
                    "embed {} | genre {}",
                    api_key_summary(self.embedding_api_key_source, &self.embedding_api_key_value),
                    api_key_summary(self.genre_api_key_source, &self.genre_api_key_value)
                ),
                theme.accent,
                theme.panel_fg,
            ),
            Line::from(""),
            section_header_line("Clustering", theme.success),
            labeled_value_line(
                "UMAP",
                &format!(
                    "{} dim / {} n",
                    self.umap_n_components.trim(),
                    self.umap_n_neighbors.trim()
                ),
                theme.success,
                theme.panel_fg,
            ),
            labeled_value_line(
                "Agglom",
                &format!(
                    "{} cluster(s) / {}",
                    self.cluster_count.trim(),
                    linkage_label(self.linkage)
                ),
                theme.success,
                theme.panel_fg,
            ),
            labeled_value_line(
                "Depth",
                if self.merge_depth.trim().is_empty() {
                    "full tree"
                } else {
                    self.merge_depth.trim()
                },
                theme.success,
                theme.panel_fg,
            ),
            Line::from(""),
            section_header_line("Tags", theme.warning),
            labeled_value_line(
                "Batch",
                self.paper_keyword_batch_size.trim(),
                theme.warning,
                theme.panel_fg,
            ),
            labeled_value_line(
                "Paper",
                self.max_keywords_per_paper.trim(),
                theme.warning,
                theme.panel_fg,
            ),
            labeled_value_line(
                "Merge",
                self.max_child_keywords_per_merge_node.trim(),
                theme.warning,
                theme.panel_fg,
            ),
            Line::from(""),
            section_header_line("Output", theme.info),
            labeled_value_line(
                "Mode",
                if self.apply_moves {
                    "apply moves"
                } else {
                    "preview only"
                },
                theme.info,
                theme.panel_fg,
            ),
            labeled_value_line(
                "Logs",
                if self.quiet {
                    "quiet"
                } else {
                    self.verbosity.label()
                },
                theme.info,
                theme.panel_fg,
            ),
        ];

        let notable_issues = analysis.issues.iter().take(4).collect::<Vec<_>>();
        if !notable_issues.is_empty() {
            lines.push(Line::from(""));
            lines.push(section_header_line("Issues", theme.error));
            for issue in notable_issues {
                lines.push(Line::from(Span::styled(
                    format!(
                        "{} {}",
                        issue.severity.marker(),
                        summarize_issue(issue, analysis)
                    ),
                    Style::default().fg(issue.severity.color()),
                )));
            }
        }

        frame.render_widget(
            Paragraph::new(lines)
                .style(theme.panel_style())
                .wrap(Wrap { trim: false })
                .block(
                    theme
                        .block(format!("{} Preview", self.panel_label()))
                        .border_style(Style::default().fg(readiness_color).bg(theme.panel_bg)),
                ),
            area,
        );
    }

    fn draw_selected_field(
        &self,
        frame: &mut Frame,
        area: Rect,
        analysis: &EmbeddingGenreTreeFormAnalysis,
        theme: ThemePalette,
    ) {
        let selected_label = embedding_field_label(self.selected);
        let selected_value = self.value(self.selected);
        let mut lines = vec![
            Line::from(Span::styled(
                selected_label,
                Style::default()
                    .fg(theme.info)
                    .bg(theme.panel_bg)
                    .add_modifier(Modifier::BOLD),
            )),
            Line::from(""),
            section_header_line("Description", theme.info),
            stylized_body_line(embedding_field_help(self.selected), theme),
            Line::from(""),
            section_header_line("Current", theme.success),
            stylized_body_line(&selected_value, theme),
        ];

        if let Some(issue) = analysis.field_issue(self.selected) {
            lines.push(Line::from(""));
            lines.push(section_header_line("Issue", issue.severity.color()));
            lines.push(Line::from(Span::styled(
                format!("{}: {}", issue.severity.title(), issue.message),
                Style::default()
                    .fg(issue.severity.color())
                    .add_modifier(Modifier::BOLD),
            )));
        }

        frame.render_widget(
            Paragraph::new(lines)
                .style(theme.panel_style())
                .wrap(Wrap { trim: false })
                .block(theme.block("Selected Field")),
            area,
        );
    }

    fn draw_column(
        &self,
        frame: &mut Frame,
        area: Rect,
        sections: &[(&str, &[usize])],
        analysis: &EmbeddingGenreTreeFormAnalysis,
        theme: ThemePalette,
    ) {
        let mut items = Vec::new();
        let mut selected_item = None;
        for (section_index, (title, fields)) in sections.iter().enumerate() {
            if fields.is_empty() {
                continue;
            }
            if section_index > 0 {
                items.push(ListItem::new(""));
            }
            items.push(ListItem::new(Line::from(Span::styled(
                (*title).to_string(),
                Style::default()
                    .fg(theme.info)
                    .bg(theme.panel_bg)
                    .add_modifier(Modifier::BOLD),
            ))));

            for field_index in *fields {
                if *field_index == Self::RUN_BUTTON_INDEX {
                    if *field_index == self.selected {
                        selected_item = Some(items.len());
                    }
                    items.push(ListItem::new(Line::styled(
                        "  [ Run Categorization ]  ",
                        Style::default()
                            .fg(theme.selection_fg)
                            .bg(theme.selection_bg)
                            .add_modifier(Modifier::BOLD),
                    )));
                    continue;
                }

                let marker = analysis
                    .field_issue(*field_index)
                    .map_or(' ', |issue| issue.severity.marker());
                let content = format!(
                    "{} {}: {}",
                    marker,
                    embedding_field_label(*field_index),
                    self.value(*field_index)
                );
                if *field_index == self.selected {
                    selected_item = Some(items.len());
                }
                if let Some(issue) = analysis.field_issue(*field_index) {
                    items.push(ListItem::new(Line::styled(
                        content,
                        Style::default().fg(issue.severity.color()),
                    )));
                } else {
                    items.push(ListItem::new(content));
                }
            }
        }

        render_selectable_list(frame, area, theme.block(""), items, selected_item, theme);
    }
}

fn badge_span(label: &str, color: Color) -> Span<'static> {
    Span::styled(
        format!("[{label}]"),
        Style::default().fg(color).add_modifier(Modifier::BOLD),
    )
}

fn section_header_line(title: &str, color: Color) -> Line<'static> {
    Line::from(Span::styled(
        title.to_string(),
        Style::default().fg(color).add_modifier(Modifier::BOLD),
    ))
}

fn labeled_value_line(
    label: &str,
    value: &str,
    label_color: Color,
    value_color: Color,
) -> Line<'static> {
    Line::from(vec![
        Span::styled(
            format!("{label:<8}"),
            Style::default()
                .fg(label_color)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(value.to_string(), Style::default().fg(value_color)),
    ])
}

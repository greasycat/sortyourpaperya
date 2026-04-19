use std::env;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use crate::{
    error::{AppError, Result},
    papers::SynthesizeCategoriesState,
    session::workspace::RunStage as WorkspaceRunStage,
    session::{RunWorkspace, stage_sequence},
    terminal::InspectReviewPrompt,
};

use super::{
    app::App,
    extract::{collect_extract_preview, render_extract_result_lines},
    forms::{
        embedding_field_label, extract_field_label, list_relative_directories, run_field_label,
    },
    model::{
        ConfirmAction, HomeAction, OperationDetail, OperationOutcome, OperationState, OperationTab,
        Overlay, RunFormMode, Screen, SessionRunAction,
    },
    session_view::rerun_stage_name,
    taxonomy_review::ReviewPhase,
};

impl App {
    pub(super) async fn handle_key(&mut self, key: KeyEvent) -> Result<()> {
        if self.consume_guarded_enter(key) {
            return Ok(());
        }

        if self.handle_overlay_key(key).await? {
            return Ok(());
        }

        match self.screen {
            Screen::Home => self.handle_home_key(key).await,
            Screen::RunForm => self.handle_run_form_key(key).await,
            Screen::ExtractForm => self.handle_extract_form_key(key).await,
            Screen::Sessions => self.handle_sessions_key(key).await,
            Screen::Operation => self.handle_operation_key(key),
            Screen::TaxonomyReview => self.handle_taxonomy_review_key(key),
        }
    }

    fn consume_guarded_enter(&mut self, key: KeyEvent) -> bool {
        if !self.guard_follow_up_enter {
            return false;
        }

        self.guard_follow_up_enter = false;
        matches!(key.code, KeyCode::Enter)
    }

    async fn handle_home_key(&mut self, key: KeyEvent) -> Result<()> {
        self.clamp_home_index();
        let action_count = self.home_actions().len();
        match key.code {
            KeyCode::Char('t') => self.cycle_theme(),
            KeyCode::Esc => self.open_quit_confirmation(),
            KeyCode::Down | KeyCode::Char('j') => {
                self.home_index = (self.home_index + 1).min(action_count.saturating_sub(1));
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.home_index = self.home_index.saturating_sub(1);
            }
            KeyCode::Enter => {
                self.screen = match self.selected_home_action() {
                    HomeAction::CategorizePureLlm => {
                        self.run_form_mode = RunFormMode::PureLlm;
                        Screen::RunForm
                    }
                    HomeAction::CategorizeEmbeddingAssisted => {
                        self.run_form_mode = RunFormMode::EmbeddingAssisted;
                        Screen::RunForm
                    }
                    HomeAction::ExtractText => Screen::ExtractForm,
                    HomeAction::Sessions => {
                        self.session_view.refresh()?;
                        Screen::Sessions
                    }
                    HomeAction::Quit => {
                        self.open_quit_confirmation();
                        Screen::Home
                    }
                };
            }
            _ => {}
        }
        Ok(())
    }

    async fn handle_extract_form_key(&mut self, key: KeyEvent) -> Result<()> {
        match key.code {
            KeyCode::Char('t') => self.cycle_theme(),
            KeyCode::Esc => self.screen = Screen::Home,
            KeyCode::Down | KeyCode::Char('j') => {
                self.extract_form.selected = (self.extract_form.selected + 1).min(4);
            }
            KeyCode::Up | KeyCode::Char('k') => {
                self.extract_form.selected = self.extract_form.selected.saturating_sub(1);
            }
            KeyCode::Left | KeyCode::Char('h') => self.extract_form.cycle_selected(-1),
            KeyCode::Right | KeyCode::Char('l') => self.extract_form.cycle_selected(1),
            KeyCode::Char('r') => {
                let args = match self.extract_form.build_args() {
                    Ok(args) => args,
                    Err(err) => {
                        self.overlay = Some(Overlay::Notice {
                            title: "Extract Configuration".to_string(),
                            message: err.to_string(),
                        });
                        return Ok(());
                    }
                };

                self.start_async_operation("Extract Text", move |tx| async move {
                    let outcome = match collect_extract_preview(args).await {
                        Ok(result) => {
                            let summary = format!(
                                "extracted {} PDF(s); {} extraction failure(s)",
                                result.papers.len(),
                                result.failures.len()
                            );
                            let detail = OperationDetail::Text {
                                title: "Extract Preview".to_string(),
                                lines: render_extract_result_lines(&result),
                                empty_message: "No extracted text was produced.".to_string(),
                            };
                            if result.failures.is_empty() {
                                OperationOutcome::success("Extract Text", summary, detail)
                            } else {
                                OperationOutcome::failure("Extract Text", summary, detail)
                            }
                        }
                        Err(err) => OperationOutcome::failure(
                            "Extract Text",
                            err.to_string(),
                            OperationDetail::None,
                        ),
                    };
                    let _ = tx.send(outcome);
                });
            }
            KeyCode::Enter => {
                if matches!(self.extract_form.selected, 0 | 1 | 3) {
                    self.overlay = Some(Overlay::EditField {
                        label: extract_field_label(self.extract_form.selected).to_string(),
                        buffer: self.extract_form.value(self.extract_form.selected),
                    });
                } else {
                    self.extract_form.cycle_selected(1);
                }
            }
            _ => {}
        }
        Ok(())
    }

    async fn handle_sessions_key(&mut self, key: KeyEvent) -> Result<()> {
        if self.session_view.preview_popup_is_open() {
            match key.code {
                KeyCode::Char('t') => self.cycle_theme(),
                KeyCode::Esc | KeyCode::Enter => self.session_view.close_preview_popup(),
                KeyCode::Tab | KeyCode::Right | KeyCode::Char('l') => {
                    self.session_view.switch_preview_tab(1);
                }
                KeyCode::BackTab | KeyCode::Left | KeyCode::Char('h') => {
                    self.session_view.switch_preview_tab(-1);
                }
                KeyCode::Char('1') | KeyCode::Char('2') | KeyCode::Char('3') => {
                    if let KeyCode::Char(key) = key.code {
                        self.session_view.set_preview_tab_for_key(key);
                    }
                }
                KeyCode::Down | KeyCode::Char('j') => self.session_view.scroll_preview(3),
                KeyCode::Up | KeyCode::Char('k') => self.session_view.scroll_preview(-3),
                KeyCode::PageDown => self.session_view.scroll_preview(10),
                KeyCode::PageUp => self.session_view.scroll_preview(-10),
                _ => {}
            }
            return Ok(());
        }

        match key.code {
            KeyCode::Char('t') => self.cycle_theme(),
            KeyCode::Esc => self.screen = Screen::Home,
            KeyCode::Char('g') => self.session_view.refresh()?,
            KeyCode::Down | KeyCode::Char('j') => self.session_view.move_selection(1),
            KeyCode::Up | KeyCode::Char('k') => self.session_view.move_selection(-1),
            KeyCode::Enter => self.session_view.open_preview_popup(),
            KeyCode::Char('r') => self.open_session_action_overlay(),
            KeyCode::Char('1')
            | KeyCode::Char('2')
            | KeyCode::Char('3')
            | KeyCode::Char('4')
            | KeyCode::Char('5') => {
                if let KeyCode::Char(key) = key.code {
                    self.session_view.set_filter_for_key(key);
                }
            }
            KeyCode::Char('v') => {
                if let Some(run) = self.session_view.selected_run() {
                    self.start_blocking_operation("Review Session", move || {
                        let workspace = RunWorkspace::open_summary(&run)?;
                        if workspace.last_completed_stage() != Some(WorkspaceRunStage::Completed) {
                            return Err(AppError::Execution(format!(
                                "run '{}' is not completed",
                                run.run_id
                            )));
                        }
                        let categories = workspace
                            .load_stage::<SynthesizeCategoriesState>(
                                WorkspaceRunStage::SynthesizeCategories,
                            )?
                            .ok_or_else(|| {
                                AppError::Execution(format!(
                                    "run '{}' has no saved synthesized categories",
                                    run.run_id
                                ))
                            })?;
                        Ok(OperationOutcome::success(
                            "Review Session",
                            format!("loaded taxonomy for {}", run.run_id),
                            OperationDetail::Tree(categories.categories),
                        )
                        .with_preferred_tab(OperationTab::Taxonomy))
                    });
                }
            }
            KeyCode::Char('d') => {
                if let Some(run) = self.session_view.selected_run() {
                    self.overlay = Some(Overlay::Confirm {
                        title: "Remove Session".to_string(),
                        message: format!("Remove saved session {}?", run.run_id),
                        action: ConfirmAction::RemoveRun(run),
                    });
                }
            }
            KeyCode::Char('c') => {
                self.overlay = Some(Overlay::Confirm {
                    title: "Clear Incomplete Sessions".to_string(),
                    message: "Clear all incomplete saved sessions for this workspace?".to_string(),
                    action: ConfirmAction::ClearIncomplete,
                });
            }
            KeyCode::Char('C') => {
                self.overlay = Some(Overlay::Confirm {
                    title: "Clear All Sessions".to_string(),
                    message:
                        "Clear all saved sessions for this workspace, including completed ones?"
                            .to_string(),
                    action: ConfirmAction::ClearAll,
                });
            }
            _ => {}
        }
        Ok(())
    }

    async fn handle_run_form_key(&mut self, key: KeyEvent) -> Result<()> {
        match self.run_form_mode {
            RunFormMode::PureLlm => self.handle_pure_run_form_key(key).await?,
            RunFormMode::EmbeddingAssisted => self.handle_embedding_run_form_key(key).await?,
        }
        Ok(())
    }

    async fn handle_pure_run_form_key(&mut self, key: KeyEvent) -> Result<()> {
        self.enforce_debug_input();

        match key.code {
            KeyCode::Char('t') => self.cycle_theme(),
            KeyCode::Esc => self.screen = Screen::Home,
            KeyCode::Down | KeyCode::Char('j') => self.run_form.select_next(),
            KeyCode::Up | KeyCode::Char('k') => self.run_form.select_previous(),
            KeyCode::Left | KeyCode::Char('h') => self.run_form.move_column_left(),
            KeyCode::Right | KeyCode::Char('l') => self.run_form.move_column_right(),
            KeyCode::Char(' ') => {
                if self.run_form.run_button_selected() {
                    self.launch_pure_run_from_form();
                } else {
                    self.run_form.toggle_selected();
                }
            }
            KeyCode::Char('r') => self.launch_pure_run_from_form(),
            KeyCode::Char('s') => {
                self.enforce_debug_input();
                let analysis = self.run_form.analysis();
                if analysis.has_errors() {
                    self.overlay = Some(Overlay::Notice {
                        title: "Fix Validation Errors".to_string(),
                        message: analysis.blocking_message(),
                    });
                    return Ok(());
                }

                let Some(config) = analysis.config else {
                    self.overlay = Some(Overlay::Notice {
                        title: "Save Config".to_string(),
                        message: "The run configuration is not ready to save yet.".to_string(),
                    });
                    return Ok(());
                };

                let Some(path) = crate::config::xdg_config_path() else {
                    self.overlay = Some(Overlay::Notice {
                        title: "Save Config".to_string(),
                        message: "Could not resolve the XDG config path.".to_string(),
                    });
                    return Ok(());
                };

                self.overlay = Some(Overlay::Confirm {
                    title: format!("Save {}", self.run_form.panel_label()),
                    message: format!(
                        "Save the current run parameters to {}?\nThis overwrites the existing config file.",
                        path.display()
                    ),
                    action: ConfirmAction::SaveRunConfig(config),
                });
            }
            KeyCode::Enter => {
                if self.run_form.run_button_selected() {
                    self.launch_pure_run_from_form();
                } else if self.run_form.editable(self.run_form.selected) {
                    if self.run_form.selected == 0 && self.debug_input.is_some() {
                        self.overlay = Some(Overlay::Notice {
                            title: "Debug Input".to_string(),
                            message: self.debug_input_notice_message().unwrap_or_else(|| {
                                "Debug mode locks the input folder.".to_string()
                            }),
                        });
                    } else if self.run_form.selected <= 1 {
                        self.open_pure_run_path_overlay()?;
                    } else {
                        let selected = self.run_form.selected;
                        self.overlay = Some(Overlay::EditField {
                            label: run_field_label(selected).to_string(),
                            buffer: self.run_form.value(selected),
                        });
                    }
                } else {
                    self.run_form.toggle_selected();
                }
            }
            _ => {}
        }

        Ok(())
    }

    async fn handle_embedding_run_form_key(&mut self, key: KeyEvent) -> Result<()> {
        match key.code {
            KeyCode::Char('t') => self.cycle_theme(),
            KeyCode::Esc => self.screen = Screen::Home,
            KeyCode::Down | KeyCode::Char('j') => self.embedding_form.select_next(),
            KeyCode::Up | KeyCode::Char('k') => self.embedding_form.select_previous(),
            KeyCode::Left | KeyCode::Char('h') => self.embedding_form.move_column_left(),
            KeyCode::Right | KeyCode::Char('l') => self.embedding_form.move_column_right(),
            KeyCode::Char(' ') => {
                if self.embedding_form.run_button_selected() {
                    self.launch_embedding_genre_tree_from_form();
                } else {
                    self.embedding_form.toggle_selected();
                }
            }
            KeyCode::Char('r') => self.launch_embedding_genre_tree_from_form(),
            KeyCode::Char('s') => {
                let analysis = self.embedding_form.analysis();
                if analysis.has_errors() {
                    self.overlay = Some(Overlay::Notice {
                        title: "Fix Validation Errors".to_string(),
                        message: analysis.blocking_message(),
                    });
                    return Ok(());
                }

                self.overlay = Some(Overlay::Confirm {
                    title: format!("Save {}", self.embedding_form.panel_label()),
                    message:
                        "Save the current embedding-assisted form parameters to the TUI preferences file?"
                            .to_string(),
                    action: ConfirmAction::SaveEmbeddingAssistedConfig,
                });
            }
            KeyCode::Enter => {
                if self.embedding_form.run_button_selected() {
                    self.launch_embedding_genre_tree_from_form();
                } else if self.embedding_form.editable(self.embedding_form.selected) {
                    let selected = self.embedding_form.selected;
                    if selected == 0 {
                        self.overlay = Some(Overlay::EditField {
                            label: embedding_field_label(selected).to_string(),
                            buffer: self.embedding_form.value(selected),
                        });
                    } else if selected == 1 {
                        self.open_embedding_path_overlay()?;
                    } else {
                        self.overlay = Some(Overlay::EditField {
                            label: embedding_field_label(selected).to_string(),
                            buffer: self.embedding_form.value(selected),
                        });
                    }
                } else {
                    self.embedding_form.toggle_selected();
                }
            }
            _ => {}
        }

        Ok(())
    }

    fn launch_pure_run_from_form(&mut self) {
        self.enforce_debug_input();
        let panel_title = self.run_form.panel_label().to_string();
        let analysis = self.run_form.analysis();
        if analysis.has_errors() {
            self.overlay = Some(Overlay::Notice {
                title: "Fix Validation Errors".to_string(),
                message: analysis.blocking_message(),
            });
            return;
        }

        let Some(config) = analysis.config else {
            self.overlay = Some(Overlay::Notice {
                title: "Run Configuration".to_string(),
                message: "The run configuration is not ready yet.".to_string(),
            });
            return;
        };
        let use_debug_tui = self.debug_tui;
        let op_tx = self.op_tx.clone();
        let operation_title = panel_title.clone();
        self.start_async_operation(&operation_title, move |_tx| async move {
            let outcome = match if use_debug_tui {
                crate::app::run_debug_tui(config).await
            } else {
                crate::run(config).await
            } {
                Ok(_) => OperationOutcome::success(
                    &panel_title,
                    "categorization completed".to_string(),
                    OperationDetail::None,
                ),
                Err(err) => {
                    OperationOutcome::failure(&panel_title, err.to_string(), OperationDetail::None)
                }
            };
            let _ = op_tx.send(outcome);
        });
    }

    fn launch_embedding_genre_tree_from_form(&mut self) {
        let panel_title = self.embedding_form.panel_label().to_string();
        let analysis = self.embedding_form.analysis();
        if analysis.has_errors() {
            self.overlay = Some(Overlay::Notice {
                title: "Fix Validation Errors".to_string(),
                message: analysis.blocking_message(),
            });
            return;
        }

        let Some(request) = analysis.request else {
            self.overlay = Some(Overlay::Notice {
                title: "Embedding-Assisted Configuration".to_string(),
                message: "The embedding-assisted categorization settings are not ready yet."
                    .to_string(),
            });
            return;
        };

        let operation_title = panel_title.clone();
        self.start_async_operation(&operation_title, move |tx| async move {
            let apply_moves = request.apply_moves;
            let outcome = match crate::app::build_reference_genre_tree_categorization(
                request.config,
                None,
                request.output_dir,
                request.cluster_count,
                request.linkage,
                Some(request.paper_keyword_batch_size),
                Some(request.umap_n_components),
                Some(request.umap_n_neighbors),
                request.merge_depth,
                Some(request.max_keywords_per_paper),
                Some(request.max_child_keywords_per_merge_node),
            )
            .await
            {
                Ok(result) => {
                    crate::terminal::report::print_report(
                        &result.run_report,
                        crate::terminal::Verbosity::new(false, false, false),
                    );
                    OperationOutcome::success(
                        &panel_title,
                        format!(
                            "{} {} planned action(s) for {} paper(s) rooted at {}",
                            if apply_moves { "applied" } else { "prepared" },
                            result.run_report.actions.len(),
                            result.genre_tree.paper_count,
                            result.destination_root.display()
                        ),
                        OperationDetail::Text {
                            title: "Genre Tree + Moves".to_string(),
                            lines: render_embedding_genre_tree_result_lines(&result),
                            empty_message: "No genre tree artifacts were produced.".to_string(),
                        },
                    )
                    .with_preferred_tab(OperationTab::Report)
                }
                Err(err) => {
                    OperationOutcome::failure(&panel_title, err.to_string(), OperationDetail::None)
                }
            };
            let _ = tx.send(outcome);
        });
    }

    fn handle_operation_key(&mut self, key: KeyEvent) -> Result<()> {
        match key.code {
            KeyCode::Char('t') => self.cycle_theme(),
            KeyCode::Tab | KeyCode::Right | KeyCode::Char('l') => self.switch_operation_tab(1),
            KeyCode::BackTab | KeyCode::Left | KeyCode::Char('h') => {
                self.switch_operation_tab(-1);
            }
            KeyCode::Char('1') => self.set_operation_tab(OperationTab::Summary),
            KeyCode::Char('2') => self.set_operation_tab(OperationTab::Logs),
            KeyCode::Char('3') => self.set_operation_tab(OperationTab::Taxonomy),
            KeyCode::Char('4') => self.set_operation_tab(OperationTab::Report),
            KeyCode::Down | KeyCode::Char('j') => self.scroll_active_operation_tab(1),
            KeyCode::Up | KeyCode::Char('k') => self.scroll_active_operation_tab(-1),
            KeyCode::Char(' ') => self.toggle_active_operation_taxonomy(),
            KeyCode::PageDown => self.scroll_active_operation_tab(10),
            KeyCode::PageUp => self.scroll_active_operation_tab(-10),
            KeyCode::Char('g') => self.jump_active_operation_tab(false),
            KeyCode::Char('G') => self.jump_active_operation_tab(true),
            KeyCode::Char('s') => {
                if !matches!(self.operation.state, OperationState::Running) {
                    self.session_view.refresh()?;
                    self.screen = Screen::Sessions;
                }
            }
            KeyCode::Esc => {
                if matches!(self.operation.state, OperationState::Running) {
                    self.overlay = Some(Overlay::Confirm {
                        title: "Abort Operation".to_string(),
                        message:
                            "Abort the current operation? Running work will stop at the next safe cancellation point."
                                .to_string(),
                        action: ConfirmAction::AbortOperation,
                    });
                } else {
                    if matches!(self.operation.origin, Screen::Sessions) {
                        self.session_view.refresh()?;
                    }
                    self.screen = self.operation.origin;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn handle_taxonomy_review_key(&mut self, key: KeyEvent) -> Result<()> {
        let Some(review) = self.taxonomy_review.as_mut() else {
            self.screen = Screen::Operation;
            return Ok(());
        };

        if review.editing {
            match key.code {
                KeyCode::Esc => review.stop_editing(),
                KeyCode::Enter => {
                    if let Some(request) = review.submit_review_request()
                        && let Some(reply) = review.take_inspect_reply()
                    {
                        let _ = reply.send(Ok(InspectReviewPrompt::Suggest(request)));
                    }
                }
                KeyCode::Backspace => review.pop_input(),
                KeyCode::Char(c) => {
                    if !key.modifiers.contains(KeyModifiers::CONTROL) {
                        review.append_input(c);
                    }
                }
                _ => {}
            }
            return Ok(());
        }

        match key.code {
            KeyCode::Char('t') => self.cycle_theme(),
            KeyCode::Tab | KeyCode::Right | KeyCode::Char('l') => review.focus_next(),
            KeyCode::BackTab | KeyCode::Left | KeyCode::Char('h') => review.focus_previous(),
            KeyCode::Down | KeyCode::Char('j') => review.scroll_focused(1),
            KeyCode::Up | KeyCode::Char('k') => review.scroll_focused(-1),
            KeyCode::Char(' ') => review.toggle_focused_tree(),
            KeyCode::Char('d') => review.toggle_selected_removal(),
            KeyCode::Char('D') => review.toggle_selected_subtree_removal(),
            KeyCode::Char('x') => {
                review.cut_selected_entry();
            }
            KeyCode::Char('p') => {
                review.paste_cut_entry();
            }
            KeyCode::PageDown => review.scroll_focused(10),
            KeyCode::PageUp => review.scroll_focused(-10),
            KeyCode::Char('g') => review.jump_focused(false),
            KeyCode::Char('G') => review.jump_focused(true),
            KeyCode::Char('s') if matches!(review.phase, ReviewPhase::Drafting) => {
                review.start_editing();
            }
            KeyCode::Char('a') => match review.phase {
                ReviewPhase::Drafting => {
                    if review.has_marked_removals() {
                        if let Some(request) = review.submit_review_request()
                            && let Some(reply) = review.take_inspect_reply()
                        {
                            let _ = reply.send(Ok(InspectReviewPrompt::Suggest(request)));
                        }
                    } else {
                        self.overlay = Some(Overlay::Confirm {
                            title: "Accept Taxonomy".to_string(),
                            message: "Accept the current taxonomy and finish the review?"
                                .to_string(),
                            action: ConfirmAction::AcceptTaxonomyBaseline,
                        });
                    }
                }
                ReviewPhase::PostSuggestionDecision => {
                    self.overlay = Some(Overlay::Confirm {
                        title: "Accept Candidate".to_string(),
                        message: "Accept this candidate taxonomy and finish the review?"
                            .to_string(),
                        action: ConfirmAction::AcceptTaxonomyCandidate,
                    });
                }
                ReviewPhase::WaitingForModel => {}
            },
            KeyCode::Char('i') if matches!(review.phase, ReviewPhase::PostSuggestionDecision) => {
                if let Some(reply) = review.take_continue_reply() {
                    let _ = reply.send(Ok(true));
                    review.promote_candidate_to_accepted();
                }
            }
            KeyCode::Char('c') | KeyCode::Esc => {
                let cancelled = if let Some(reply) = review.take_inspect_reply() {
                    let _ = reply.send(Err("inspect-output cancelled".to_string()));
                    true
                } else if let Some(reply) = review.take_continue_reply() {
                    let _ = reply.send(Err("inspect-output cancelled".to_string()));
                    true
                } else {
                    false
                };

                if cancelled {
                    self.finish_taxonomy_review();
                }
            }
            _ => {}
        }

        Ok(())
    }

    async fn handle_overlay_key(&mut self, key: KeyEvent) -> Result<bool> {
        let Some(mut overlay) = self.overlay.take() else {
            return Ok(false);
        };

        let handled = match &mut overlay {
            Overlay::EditField { buffer, .. } => {
                match key.code {
                    KeyCode::Esc => {}
                    KeyCode::Enter => {
                        self.apply_edit(buffer.clone())?;
                    }
                    KeyCode::Backspace => {
                        buffer.pop();
                        self.overlay = Some(overlay);
                        return Ok(true);
                    }
                    KeyCode::Char(c) => {
                        if !key.modifiers.contains(KeyModifiers::CONTROL) {
                            buffer.push(c);
                            self.overlay = Some(overlay);
                        }
                        return Ok(true);
                    }
                    _ => {
                        self.overlay = Some(overlay);
                        return Ok(true);
                    }
                }
                return Ok(true);
            }
            Overlay::SelectPath {
                buffer,
                directories,
                selected,
                ..
            } => {
                match key.code {
                    KeyCode::Esc => {}
                    KeyCode::Enter => {
                        self.apply_edit(buffer.clone())?;
                    }
                    KeyCode::Down => {
                        *selected = (*selected + 1).min(directories.len().saturating_sub(1));
                        self.overlay = Some(overlay);
                        return Ok(true);
                    }
                    KeyCode::Up => {
                        *selected = selected.saturating_sub(1);
                        self.overlay = Some(overlay);
                        return Ok(true);
                    }
                    KeyCode::Tab | KeyCode::Right => {
                        if let Some(choice) = directories.get(*selected).cloned() {
                            *buffer = choice;
                            Self::refresh_path_overlay(buffer, directories, selected)?;
                        }
                        self.overlay = Some(overlay);
                        return Ok(true);
                    }
                    KeyCode::Backspace => {
                        buffer.pop();
                        Self::refresh_path_overlay(buffer, directories, selected)?;
                        self.overlay = Some(overlay);
                        return Ok(true);
                    }
                    KeyCode::Char(c) => {
                        if !key.modifiers.contains(KeyModifiers::CONTROL) {
                            buffer.push(c);
                            Self::refresh_path_overlay(buffer, directories, selected)?;
                            self.overlay = Some(overlay);
                        }
                        return Ok(true);
                    }
                    _ => {
                        self.overlay = Some(overlay);
                        return Ok(true);
                    }
                }
                return Ok(true);
            }
            Overlay::Confirm { action, .. } => match key.code {
                KeyCode::Char('y') | KeyCode::Enter => {
                    self.confirm_action(action.clone())?;
                    return Ok(true);
                }
                KeyCode::Esc => {
                    return Ok(true);
                }
                _ => {
                    self.overlay = Some(overlay);
                    return Ok(true);
                }
            },
            Overlay::Notice { .. } => match key.code {
                KeyCode::Enter | KeyCode::Esc => true,
                _ => {
                    self.overlay = Some(overlay);
                    return Ok(true);
                }
            },
            Overlay::SelectSessionAction { run_id, selected } => {
                match key.code {
                    KeyCode::Down | KeyCode::Char('j') => {
                        *selected =
                            (*selected + 1).min(SessionRunAction::ALL.len().saturating_sub(1));
                        self.overlay = Some(overlay);
                    }
                    KeyCode::Up | KeyCode::Char('k') => {
                        *selected = selected.saturating_sub(1);
                        self.overlay = Some(overlay);
                    }
                    KeyCode::Char('1')
                    | KeyCode::Char('2')
                    | KeyCode::Char('3')
                    | KeyCode::Char('4') => {
                        if let KeyCode::Char(key) = key.code
                            && let Some(action) = SessionRunAction::from_key(key)
                        {
                            *selected = action.index();
                        }
                        self.overlay = Some(overlay);
                    }
                    KeyCode::Enter => {
                        let action = SessionRunAction::from_index(*selected);
                        if action.is_rerun() {
                            self.open_rerun_overlay_for_run(
                                run_id.clone(),
                                action.apply_override(),
                            )?;
                        } else {
                            self.start_resume_session_operation(
                                run_id.clone(),
                                action.apply_override(),
                            );
                        }
                    }
                    KeyCode::Esc => {}
                    _ => {
                        self.overlay = Some(overlay);
                        return Ok(true);
                    }
                }
                return Ok(true);
            }
            Overlay::SelectRerunStage {
                stages,
                selected,
                run_id,
                apply,
                ..
            } => {
                match key.code {
                    KeyCode::Down | KeyCode::Char('j') => {
                        *selected = (*selected + 1).min(stages.len().saturating_sub(1));
                        self.overlay = Some(overlay);
                    }
                    KeyCode::Up | KeyCode::Char('k') => {
                        *selected = selected.saturating_sub(1);
                        self.overlay = Some(overlay);
                    }
                    KeyCode::Enter => {
                        if let Some(stage) = stages.get(*selected).copied() {
                            self.start_rerun_session_operation(run_id.clone(), stage, *apply);
                        }
                    }
                    KeyCode::Esc => {}
                    _ => {
                        self.overlay = Some(overlay);
                        return Ok(true);
                    }
                }
                return Ok(true);
            }
        };

        Ok(handled)
    }

    fn confirm_action(&mut self, action: ConfirmAction) -> Result<()> {
        match action {
            ConfirmAction::Quit => {
                self.should_quit = true;
            }
            ConfirmAction::AbortOperation => {
                crate::terminal::current_backend().request_cancel();
            }
            ConfirmAction::SaveRunConfig(config) => {
                let path = crate::config::save_xdg_config(&config)?;
                self.overlay = Some(Overlay::Notice {
                    title: "Config Saved".to_string(),
                    message: format!("Saved current run parameters to {}", path.display()),
                });
            }
            ConfirmAction::SaveEmbeddingAssistedConfig => {
                let path = crate::prefs::save_tui_preferences(&self.current_tui_preferences())?;
                self.overlay = Some(Overlay::Notice {
                    title: "Preferences Saved".to_string(),
                    message: format!(
                        "Saved embedding-assisted form preferences to {}",
                        path.display()
                    ),
                });
            }
            ConfirmAction::RemoveRun(run) => {
                self.guard_follow_up_enter = true;
                match RunWorkspace::remove_run(&run) {
                    Ok(_) => {
                        self.screen = Screen::Sessions;
                        if let Err(err) = self.session_view.refresh() {
                            self.overlay = Some(Overlay::Notice {
                                title: "Remove Session".to_string(),
                                message: err.to_string(),
                            });
                        }
                    }
                    Err(err) => {
                        self.screen = Screen::Sessions;
                        self.overlay = Some(Overlay::Notice {
                            title: "Remove Session".to_string(),
                            message: err.to_string(),
                        });
                    }
                }
            }
            ConfirmAction::ClearIncomplete => {
                self.guard_follow_up_enter = true;
                self.start_blocking_operation("Clear Incomplete Sessions", move || {
                    let removed = RunWorkspace::clear_incomplete_runs()?;
                    Ok(OperationOutcome::success(
                        "Clear Incomplete Sessions",
                        format!("cleared {} incomplete session(s)", removed.len()),
                        OperationDetail::None,
                    ))
                });
            }
            ConfirmAction::ClearAll => {
                self.guard_follow_up_enter = true;
                self.start_blocking_operation("Clear All Sessions", move || {
                    let removed = RunWorkspace::clear_all_runs()?;
                    Ok(OperationOutcome::success(
                        "Clear All Sessions",
                        format!("cleared {} saved session(s)", removed.len()),
                        OperationDetail::None,
                    ))
                });
            }
            ConfirmAction::AcceptTaxonomyBaseline => {
                if let Some(review) = self.taxonomy_review.as_mut()
                    && let Some(reply) = review.take_inspect_reply()
                {
                    let _ = reply.send(Ok(InspectReviewPrompt::Accept));
                    self.finish_taxonomy_review();
                }
            }
            ConfirmAction::AcceptTaxonomyCandidate => {
                if let Some(review) = self.taxonomy_review.as_mut()
                    && let Some(reply) = review.take_continue_reply()
                {
                    let _ = reply.send(Ok(false));
                    self.finish_taxonomy_review();
                }
            }
        }
        Ok(())
    }

    fn open_quit_confirmation(&mut self) {
        self.overlay = Some(Overlay::Confirm {
            title: "Quit".to_string(),
            message: "Quit SortYourPapers?".to_string(),
            action: ConfirmAction::Quit,
        });
    }

    fn open_session_action_overlay(&mut self) {
        let Some(run_id) = self.session_view.selected_run_id() else {
            return;
        };
        self.overlay = Some(Overlay::SelectSessionAction {
            run_id,
            selected: SessionRunAction::ResumePreview.index(),
        });
    }

    fn open_rerun_overlay_for_run(&mut self, run_id: String, apply: bool) -> Result<()> {
        let run = self
            .session_view
            .selected_run()
            .filter(|selected| selected.run_id == run_id)
            .ok_or_else(|| AppError::Execution(format!("run '{run_id}' is no longer selected")))?;
        let workspace = RunWorkspace::open_summary(&run)?;
        let config = workspace.load_config()?;
        let stages = stage_sequence(config.rebuild && config.output.exists(), true);
        self.overlay = Some(Overlay::SelectRerunStage {
            run_id,
            apply,
            config,
            stages,
            selected: 0,
        });
        Ok(())
    }

    fn start_resume_session_operation(&mut self, run_id: String, apply: bool) {
        self.start_async_operation("Resume Session", move |tx| async move {
            match crate::resume_run(Some(run_id.clone()), apply, 0, false).await {
                Ok(_) => tx.send(OperationOutcome::success(
                    "Resume Session",
                    format!(
                        "resumed {run_id} in {} mode",
                        if apply { "apply" } else { "preview" }
                    ),
                    OperationDetail::None,
                )),
                Err(err) => tx.send(OperationOutcome::failure(
                    "Resume Session",
                    err.to_string(),
                    OperationDetail::None,
                )),
            }
            .ok();
        });
    }

    fn start_rerun_session_operation(
        &mut self,
        run_id: String,
        stage: WorkspaceRunStage,
        apply: bool,
    ) {
        self.start_async_operation("Rerun Session", move |tx| async move {
            match crate::rerun_run(Some(run_id.clone()), Some(stage), apply, 0, false).await {
                Ok(_) => tx.send(OperationOutcome::success(
                    "Rerun Session",
                    format!(
                        "reran {run_id} from {} in {} mode",
                        rerun_stage_name(stage),
                        if apply { "apply" } else { "preview" }
                    ),
                    OperationDetail::None,
                )),
                Err(err) => tx.send(OperationOutcome::failure(
                    "Rerun Session",
                    err.to_string(),
                    OperationDetail::None,
                )),
            }
            .ok();
        });
    }

    fn open_pure_run_path_overlay(&mut self) -> Result<()> {
        let selected = self.run_form.selected;
        let buffer = self.run_form.value(selected);
        let directories = Self::path_overlay_directories(&buffer)?;
        self.overlay = Some(Overlay::SelectPath {
            label: run_field_label(selected).to_string(),
            buffer,
            selected: 0,
            directories,
        });
        Ok(())
    }

    fn open_embedding_path_overlay(&mut self) -> Result<()> {
        let selected = self.embedding_form.selected;
        let buffer = self.embedding_form.value(selected);
        let directories = Self::path_overlay_directories(&buffer)?;
        self.overlay = Some(Overlay::SelectPath {
            label: embedding_field_label(selected).to_string(),
            buffer,
            selected: 0,
            directories,
        });
        Ok(())
    }

    fn refresh_path_overlay(
        buffer: &str,
        directories: &mut Vec<String>,
        selected: &mut usize,
    ) -> Result<()> {
        *directories = Self::path_overlay_directories(buffer)?;
        *selected = (*selected).min(directories.len().saturating_sub(1));
        Ok(())
    }

    fn path_overlay_directories(buffer: &str) -> Result<Vec<String>> {
        let cwd = env::current_dir()?;
        Ok(list_relative_directories(&cwd, buffer))
    }
}

fn render_embedding_genre_tree_result_lines(
    result: &crate::papers::genre_tree::ReferenceGenreCategorizationReport,
) -> Vec<String> {
    let report = &result.genre_tree;
    let mut lines = vec![
        format!("manifest: {}", report.manifest_path.display()),
        format!("artifact output: {}", report.output_dir.display()),
        format!(
            "move destination root: {}",
            result.destination_root.display()
        ),
        format!(
            "mode: {}",
            if result.run_report.dry_run {
                "preview"
            } else {
                "apply"
            }
        ),
        format!("planned actions: {}", result.run_report.actions.len()),
        format!("moved files: {}", result.moved_files),
        format!(
            "embedding chunks processed: {}",
            result.run_report.embedding_chunks_processed
        ),
        String::new(),
        format!(
            "embedding model: {} / {}",
            report.embedding_provider, report.embedding_model
        ),
        format!(
            "genre model: {} / {}",
            report.genre_provider, report.genre_model
        ),
        format!(
            "umap: {} component(s), {} neighbor(s)",
            report.umap_n_components, report.umap_n_neighbors
        ),
        format!(
            "agglomerative: {} flat cluster(s), {} linkage",
            report.flat_cluster_count, report.linkage
        ),
        format!(
            "merge depth: {}",
            report
                .merge_depth
                .map_or_else(|| "full tree".to_string(), |depth| depth.to_string())
        ),
        format!("full tree levels: {}", report.full_tree_level_count),
        format!("exported tree levels: {}", report.tree_level_count),
        String::new(),
        format!("ARI: {:.4}", report.ari),
        format!("NMI: {:.4}", report.nmi),
        String::new(),
        format!("paper keywords: {}", report.paper_keywords_path.display()),
        format!("genre tree json: {}", report.json_path.display()),
        format!("genre tree markdown: {}", report.markdown_path.display()),
    ];
    if !result.run_report.actions.is_empty() {
        lines.push(String::new());
        lines.push("sample destinations:".to_string());
        lines.extend(
            result
                .run_report
                .actions
                .iter()
                .take(5)
                .map(|action| format!("  - {}", action.destination.display())),
        );
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::render_embedding_genre_tree_result_lines;
    use crate::{
        llm::LlmUsageSummary,
        papers::cluster::EmbeddingComputationSummary,
        papers::genre_tree::{
            GenreTreeNode, ReferenceGenreCategorizationReport, ReferenceGenreTreeReport,
        },
        report::RunReport,
    };
    use std::path::PathBuf;

    #[test]
    fn embedding_genre_tree_result_lines_include_chunk_count() {
        let mut run_report = RunReport::new(true);
        run_report.embedding_chunks_processed = 27;
        let result = ReferenceGenreCategorizationReport {
            genre_tree: ReferenceGenreTreeReport {
                manifest_path: PathBuf::from("/tmp/demo.toml"),
                output_dir: PathBuf::from("/tmp/artifacts"),
                paper_keywords_path: PathBuf::from("/tmp/artifacts/paper_keywords.json"),
                json_path: PathBuf::from("/tmp/artifacts/genre_tree.json"),
                markdown_path: PathBuf::from("/tmp/artifacts/genre_tree.md"),
                set_id: "demo".to_string(),
                embedding_provider: "openai".to_string(),
                embedding_model: "text-embedding-3-small".to_string(),
                genre_provider: "openai".to_string(),
                genre_model: "gpt-4.1-mini".to_string(),
                transform: "fast-umap-10".to_string(),
                umap_n_components: 10,
                umap_n_neighbors: 15,
                linkage: "average".to_string(),
                distance_metric: "cosine".to_string(),
                embedding_strategy: "cleaned-prose-chunked-mean-pool-v1".to_string(),
                max_chunk_chars: 4000,
                paper_count: 4,
                flat_cluster_count: 2,
                ari: 0.1,
                nmi: 0.2,
                full_tree_level_count: 3,
                tree_level_count: 2,
                merge_depth: Some(2),
                paper_keyword_batch_size: 20,
                max_keywords_per_paper: 12,
                max_child_keywords_per_merge_node: 40,
                embedding_computation: EmbeddingComputationSummary {
                    documents_embedded: 1,
                    documents_reused: 3,
                    chunk_count: 27,
                },
                embedding_usage: LlmUsageSummary::default(),
                paper_keyword_usage: LlmUsageSummary::default(),
                node_keyword_usage: LlmUsageSummary::default(),
                paper_keywords: Vec::new(),
                tree: GenreTreeNode {
                    node_id: "root".to_string(),
                    node_type: "root".to_string(),
                    merge_height: 0.0,
                    tree_level: 1,
                    paper_count: 4,
                    paper_ids: Vec::new(),
                    representative_titles: Vec::new(),
                    flat_cluster_label: None,
                    genre_keywords: Vec::new(),
                    keyword_source_counts: Vec::new(),
                    children: Vec::new(),
                },
            },
            destination_root: PathBuf::from("/tmp/output"),
            run_report,
            moved_files: 0,
        };

        let lines = render_embedding_genre_tree_result_lines(&result);

        assert!(
            lines
                .iter()
                .any(|line| line.contains("embedding chunks processed: 27"))
        );
    }
}

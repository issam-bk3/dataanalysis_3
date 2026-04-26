"""
AXIOM — Extra Pages Module
Contains: individual prediction, time series, drift monitor, batch scoring
These are injected at runtime via exec into the main app context.
"""

EXTRA_PAGES_CODE = '''

# ── Guard already handled above ──────────────────────────────────
# This code runs in the same namespace as app.py (all session state available)

# ════════════════════════════════════════════════════════════════
# PAGE: PRÉDICTION INDIVIDUELLE
# ════════════════════════════════════════════════════════════════
if page == "🎯 Prédire":
    st.markdown("""<div style="font-family:'Playfair Display',serif;font-size:2rem;
    font-weight:900;color:#0d1117;margin-bottom:4px;">Prédiction individuelle</div>""",
    unsafe_allow_html=True)
    st.markdown(f"""<div style="font-size:0.82rem;color:#6b7a8d;margin-bottom:24px;">
    Entrez les valeurs d'un individu — AXIOM prédit instantanément et explique le résultat.</div>""",
    unsafe_allow_html=True)

    if not results or not best:
        st.warning("Lancez d'abord l'analyse depuis l'onglet Accueil.")
        st.stop()

    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.impute import SimpleImputer

    best_model = results[best]["model"]
    num_cols_p = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols_p = df.select_dtypes(include="object").columns.tolist()
    feat_cols  = X.columns.tolist()

    st.markdown("""<div class="ai-explain">
    <div class="ai-label">◆ Mode prédiction</div>
    Remplissez les champs ci-dessous. Les valeurs par défaut sont les moyennes du dataset.
    AXIOM calcule la prédiction en temps réel et vous explique le résultat.
    </div>""", unsafe_allow_html=True)

    # Build input form
    input_vals = {}
    original_df_cols = [c for c in df.columns if c != target]

    n_form_cols = 3
    form_rows = [original_df_cols[i:i+n_form_cols] for i in range(0, len(original_df_cols), n_form_cols)]

    for row_cols in form_rows:
        fcols = st.columns(len(row_cols))
        for i, col_name in enumerate(row_cols):
            with fcols[i]:
                col_data = df[col_name].dropna()
                if col_data.dtype in ["float64","float32","int64","int32"]:
                    mean_v = float(col_data.mean())
                    min_v  = float(col_data.min())
                    max_v  = float(col_data.max())
                    val = st.number_input(
                        col_name,
                        min_value=min_v,
                        max_value=max_v,
                        value=mean_v,
                        key=f"pred_{col_name}"
                    )
                    input_vals[col_name] = val
                elif col_data.dtype == "object":
                    opts = col_data.unique().tolist()
                    val = st.selectbox(col_name, opts, key=f"pred_{col_name}")
                    input_vals[col_name] = val

    st.markdown("<br>", unsafe_allow_html=True)
    pred_btn = st.button("🔮 Prédire maintenant", type="primary")

    if pred_btn:
        try:
            # Build input df
            input_df = pd.DataFrame([input_vals])

            # Replicate preprocessing from auto_prepare_features
            X_input = input_df.copy()
            drop_cols_p = []
            for c in X_input.columns:
                if X_input[c].dtype == "object" and X_input[c].nunique() > 50:
                    drop_cols_p.append(c)
                if any(k in c.lower() for k in ["date","id","index"]):
                    drop_cols_p.append(c)
            X_input = X_input.drop(columns=list(set(drop_cols_p)), errors="ignore")

            for c in X_input.select_dtypes(include="object").columns:
                le2 = LabelEncoder()
                full_vals = df[c].dropna().astype(str).tolist() + [str(X_input[c].iloc[0])]
                le2.fit(full_vals)
                X_input[c] = le2.transform(X_input[c].astype(str))

            # Align columns with training
            for c in feat_cols:
                if c not in X_input.columns:
                    X_input[c] = 0
            X_input = X_input[feat_cols]

            imp2 = SimpleImputer(strategy="median")
            imp2.fit(X.values)
            X_input_arr = imp2.transform(X_input.values)

            from sklearn.preprocessing import StandardScaler as SS2
            sc2 = SS2()
            sc2.fit(X.values)
            X_input_sc = sc2.transform(X_input_arr)

            prediction = best_model.predict(X_input_sc)[0]

            proba_val = None
            if hasattr(best_model, "predict_proba"):
                proba_arr = best_model.predict_proba(X_input_sc)[0]
                proba_val = proba_arr.max()
                proba_class = best_model.classes_[proba_arr.argmax()]

            # Display result
            is_cls2 = problem in ("binary_classification","multiclass_classification")
            pred_color = "#0066ff"
            if is_cls2:
                if str(prediction) in ["1","True","Oui","yes","Yes","1.0"]:
                    pred_color = "#de3618"
                elif str(prediction) in ["0","False","Non","no","No","0.0"]:
                    pred_color = "#00875a"

            st.markdown(f"""
            <div style="background:linear-gradient(135deg,#f8faff,#e8f0fe);border:2px solid {pred_color};
                        border-radius:12px;padding:28px 32px;text-align:center;margin:20px 0;">
              <div style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:#6b7a8d;
                          letter-spacing:3px;text-transform:uppercase;margin-bottom:8px;">Prédiction</div>
              <div style="font-family:'Playfair Display',serif;font-size:2.5rem;font-weight:900;
                          color:{pred_color};line-height:1;">{prediction}</div>
              <div style="font-size:0.85rem;color:#6b7a8d;margin-top:8px;">Variable : <strong>{target}</strong></div>
              {f'<div style="margin-top:12px;font-size:1rem;color:{pred_color};font-weight:600;">Confiance : {proba_val*100:.1f}%</div>' if proba_val else ''}
            </div>
            """, unsafe_allow_html=True)

            # AI explanation
            input_summary = " | ".join([f"{k}={v}" for k, v in list(input_vals.items())[:8]])
            best_res2 = results[best]
            imp_series2 = pd.Series(best_res2.get("importances", [0]*len(feat_cols)), index=feat_cols).sort_values(ascending=False)
            top3 = imp_series2.head(3).index.tolist()

            with st.spinner("AXIOM génère l'explication..."):
                expl_pred = ai_explain(f"""
Tu es AXIOM, un assistant expert. Explique en français clair et simple (150 mots max) pourquoi
le modèle {best} prédit "{prediction}" pour cet individu.

Valeurs saisies : {input_summary}
Variable cible : {target}
{"Confiance : " + f"{proba_val*100:.1f}%" if proba_val else ""}
Variables les plus importantes dans le modèle : {", ".join(top3)}

Explique :
1. Ce que cette prédiction signifie concrètement
2. Quelles valeurs saisies ont le plus influencé ce résultat
3. Ce qu'on pourrait faire pour changer cette prédiction (si pertinent)

Sois chaleureux, précis, sans jargon. Commence directement par l'explication.
""")

            st.markdown(f"""
            <div class="ai-explain">
              <div class="ai-label">◆ AXIOM explique cette prédiction</div>
              {expl_pred.replace(chr(10), "<br>")}
            </div>
            """, unsafe_allow_html=True)

            # Feature contribution visualization
            if best_res2.get("importances") is not None:
                imp_df2 = pd.DataFrame({
                    "Variable": feat_cols,
                    "Importance globale": best_res2["importances"],
                    "Valeur saisie": [X_input_sc[0][i] for i in range(len(feat_cols))]
                }).sort_values("Importance globale", ascending=False).head(10)

                fig_contrib = go.Figure()
                fig_contrib.add_trace(go.Bar(
                    x=imp_df2["Importance globale"],
                    y=imp_df2["Variable"],
                    orientation="h",
                    marker=dict(
                        color=imp_df2["Valeur saisie"],
                        colorscale=[[0,"#de3618"],[0.5,"#e4e8ed"],[1,"#0066ff"]],
                        showscale=True,
                        colorbar=dict(title="Valeur (normalisée)")
                    ),
                    name="Contribution"
                ))
                PT(fig_contrib, 360)
                fig_contrib.update_layout(
                    title="Impact des variables sur cette prédiction",
                    xaxis_title="Importance globale",
                    yaxis=dict(autorange="reversed")
                )
                st.plotly_chart(fig_contrib, use_container_width=True)

        except Exception as e:
            st.error(f"Erreur de prédiction : {e}")
            st.exception(e)

# ════════════════════════════════════════════════════════════════
# PAGE: SCORING EN BATCH
# ════════════════════════════════════════════════════════════════
elif page == "📦 Scoring Batch":
    st.markdown("""<div style="font-family:'Playfair Display',serif;font-size:2rem;
    font-weight:900;color:#0d1117;margin-bottom:4px;">Scoring en batch</div>""",
    unsafe_allow_html=True)
    st.markdown("""<div style="font-size:0.82rem;color:#6b7a8d;margin-bottom:24px;">
    Uploadez un nouveau fichier sans variable cible — AXIOM prédit pour toutes les lignes
    et génère un fichier scoré téléchargeable.</div>""", unsafe_allow_html=True)

    if not results or not best:
        st.warning("Lancez d'abord l'analyse depuis l'onglet Accueil.")
        st.stop()

    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.impute import SimpleImputer

    col_upload, col_info = st.columns([3, 2])

    with col_info:
        st.markdown("""<div class="ai-explain">
        <div class="ai-label">◆ Comment ça marche</div>
        <ol style="padding-left:16px;line-height:2;">
          <li>Uploadez un fichier CSV/Excel <strong>sans</strong> la colonne cible</li>
          <li>AXIOM applique le meilleur modèle sur chaque ligne</li>
          <li>Téléchargez le fichier enrichi avec les prédictions</li>
        </ol>
        Le fichier doit avoir les mêmes colonnes que le dataset d'entraînement.
        </div>""", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="kpi-card" style="--kpi-color:#0066ff;margin-top:12px;">
          <div class="kpi-label">Modèle actif</div>
          <div style="font-size:0.88rem;color:#3a4455;margin-top:8px;line-height:1.8;">
            <strong>{best}</strong><br>
            Cible : <em>{target}</em><br>
            Score CV : {results[best].get("cv_mean",0):.4f}
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Option: score the training dataset itself
        if st.button("📊 Scorer le dataset actuel", type="secondary"):
            st.session_state["batch_df_to_score"] = df.drop(columns=[target], errors="ignore")
            st.session_state["batch_source"] = "current"

    with col_upload:
        batch_file = st.file_uploader("Fichier à scorer (CSV ou Excel)",
                                       type=["csv","xlsx","xls"], label_visibility="collapsed")
        if batch_file:
            ext_b = batch_file.name.rsplit(".",1)[-1].lower()
            try:
                if ext_b == "csv":
                    df_batch = pd.read_csv(io.BytesIO(batch_file.read()))
                else:
                    df_batch = pd.read_excel(io.BytesIO(batch_file.read()))
                st.session_state["batch_df_to_score"] = df_batch
                st.session_state["batch_source"] = "upload"
                st.success(f"✓ {batch_file.name} — {df_batch.shape[0]:,} lignes chargées")
            except Exception as e:
                st.error(str(e))

    # Process scoring
    if "batch_df_to_score" in st.session_state and st.session_state["batch_df_to_score"] is not None:
        df_to_score = st.session_state["batch_df_to_score"].copy()
        st.markdown('<hr class="section-sep">', unsafe_allow_html=True)

        with st.spinner(f"Scoring de {df_to_score.shape[0]:,} lignes..."):
            try:
                X_batch = df_to_score.copy()
                X_batch = X_batch.drop(columns=[target], errors="ignore")

                for c in X_batch.select_dtypes(include="object").columns:
                    le_b = LabelEncoder()
                    ref_vals = df[c].dropna().astype(str).tolist()
                    batch_vals = X_batch[c].fillna("__missing__").astype(str).tolist()
                    all_vals = list(set(ref_vals + batch_vals))
                    le_b.fit(all_vals)
                    X_batch[c] = le_b.transform(X_batch[c].fillna("__missing__").astype(str))

                for c in X.columns:
                    if c not in X_batch.columns:
                        X_batch[c] = 0
                X_batch = X_batch[X.columns]

                imp_b = SimpleImputer(strategy="median")
                imp_b.fit(X.values)
                X_batch_imp = imp_b.transform(X_batch.values)

                sc_b = StandardScaler()
                sc_b.fit(X.values)
                X_batch_sc = sc_b.transform(X_batch_imp)

                best_model = results[best]["model"]
                predictions_b = best_model.predict(X_batch_sc)

                df_scored = df_to_score.copy()
                df_scored[f"AXIOM_pred_{target}"] = predictions_b

                if hasattr(best_model, "predict_proba"):
                    proba_b = best_model.predict_proba(X_batch_sc)
                    df_scored["AXIOM_confiance"] = proba_b.max(axis=1).round(4)
                    if problem == "binary_classification":
                        df_scored["AXIOM_proba_positif"] = proba_b[:, 1].round(4)
                        df_scored["AXIOM_risque"] = pd.cut(
                            proba_b[:, 1],
                            bins=[0, 0.3, 0.6, 1.0],
                            labels=["Faible", "Moyen", "Élevé"]
                        )

                # Stats
                n_pos = (predictions_b == 1).sum() if problem == "binary_classification" else None
                st.markdown(f"""
                <div style="display:flex;gap:12px;flex-wrap:wrap;margin:16px 0;">
                  <span class="insight-pill pill-blue">✓ {df_to_score.shape[0]:,} lignes scorées</span>
                  {f'<span class="insight-pill pill-red">{n_pos} prédictions positives ({n_pos/len(predictions_b)*100:.1f}%)</span>' if n_pos is not None else ""}
                  <span class="insight-pill pill-green">Modèle : {best}</span>
                </div>
                """, unsafe_allow_html=True)

                # Preview
                st.markdown("**Aperçu des résultats**")
                st.dataframe(df_scored.head(20), use_container_width=True, hide_index=True)

                # Distribution des prédictions
                pred_col2, dist_col2 = st.columns(2)
                with pred_col2:
                    vc_pred = pd.Series(predictions_b).value_counts().reset_index()
                    vc_pred.columns = ["Prédiction","Count"]
                    fig_pred_b = go.Figure(go.Bar(
                        x=vc_pred["Prédiction"].astype(str),
                        y=vc_pred["Count"],
                        marker_color=COLORS[:len(vc_pred)],
                        text=[f"{v/len(predictions_b)*100:.1f}%" for v in vc_pred["Count"]],
                        textposition="outside"
                    ))
                    PT(fig_pred_b, 280)
                    fig_pred_b.update_layout(title="Distribution des prédictions",
                                              xaxis_title="Classe prédite", yaxis_title="Effectif")
                    st.plotly_chart(fig_pred_b, use_container_width=True)

                with dist_col2:
                    if "AXIOM_confiance" in df_scored.columns:
                        fig_conf = go.Figure(go.Histogram(
                            x=df_scored["AXIOM_confiance"],
                            nbinsx=30, marker_color="#0066ff", opacity=0.8
                        ))
                        PT(fig_conf, 280)
                        fig_conf.update_layout(title="Distribution de la confiance",
                                                xaxis_title="Score de confiance", yaxis_title="Effectif")
                        st.plotly_chart(fig_conf, use_container_width=True)

                # Download
                csv_scored = df_scored.to_csv(index=False).encode()
                st.download_button(
                    "⬇ Télécharger le fichier scoré (.csv)",
                    csv_scored,
                    f"axiom_scored_{target}.csv",
                    "text/csv"
                )

                buf_b = io.BytesIO()
                with pd.ExcelWriter(buf_b, engine="openpyxl") as w:
                    df_scored.to_excel(w, sheet_name="Résultats scorés", index=False)
                    pd.DataFrame({"Méta": ["Modèle","Cible","Lignes","Score CV"],
                                  "Valeur": [best, target, len(df_scored), f"{results[best].get('cv_mean',0):.4f}"]
                                  }).to_excel(w, sheet_name="Métadonnées", index=False)
                st.download_button(
                    "⬇ Télécharger Excel enrichi (.xlsx)",
                    buf_b.getvalue(),
                    f"axiom_scored_{target}.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )

            except Exception as e:
                st.error(f"Erreur scoring : {e}")
                st.exception(e)

# ════════════════════════════════════════════════════════════════
# PAGE: ANALYSE TEMPORELLE
# ════════════════════════════════════════════════════════════════
elif page == "📅 Temporel":
    st.markdown("""<div style="font-family:'Playfair Display',serif;font-size:2rem;
    font-weight:900;color:#0d1117;margin-bottom:4px;">Analyse temporelle</div>""",
    unsafe_allow_html=True)
    st.markdown("""<div style="font-size:0.82rem;color:#6b7a8d;margin-bottom:24px;">
    Décomposition, tendances, saisonnalité et prévisions sur vos données temporelles.</div>""",
    unsafe_allow_html=True)

    # Detect datetime columns
    dt_cols_t = []
    for c in df.columns:
        if "date" in c.lower() or "time" in c.lower() or "mois" in c.lower() or "année" in c.lower():
            try:
                pd.to_datetime(df[c])
                dt_cols_t.append(c)
            except: pass
    dt_cols_t += df.select_dtypes(include="datetime").columns.tolist()
    dt_cols_t = list(set(dt_cols_t))

    num_cols_t = df.select_dtypes(include=np.number).columns.tolist()

    if not dt_cols_t:
        st.markdown("""<div class="ai-explain">
        <div class="ai-label">⚠ Aucune colonne temporelle détectée</div>
        Ce dataset ne contient pas de colonne date/temps identifiable.
        Vous pouvez utiliser un index temporel si vos données sont ordonnées par temps.
        </div>""", unsafe_allow_html=True)

        use_index = st.checkbox("Utiliser l'index comme axe temporel (données ordonnées)")
        if use_index and num_cols_t:
            ts_col_v = st.selectbox("Variable à analyser", num_cols_t)
            ts_series = df[ts_col_v].reset_index(drop=True)
            ts_index  = np.arange(len(ts_series))
        else:
            st.stop()
    else:
        c_date, c_val = st.columns(2)
        with c_date:
            ts_date_col = st.selectbox("Colonne date", dt_cols_t)
        with c_val:
            ts_col_v = st.selectbox("Variable à analyser", num_cols_t)

        try:
            df_ts = df.copy()
            df_ts[ts_date_col] = pd.to_datetime(df_ts[ts_date_col])
            df_ts = df_ts.sort_values(ts_date_col)
            df_ts = df_ts.groupby(ts_date_col)[ts_col_v].mean().reset_index()
            ts_series = df_ts[ts_col_v]
            ts_index  = df_ts[ts_date_col]
        except Exception as e:
            st.error(f"Erreur : {e}")
            st.stop()

    tab_ts1, tab_ts2, tab_ts3, tab_ts4 = st.tabs([
        "Série temporelle", "Décomposition", "Anomalies temporelles", "Prévisions"
    ])

    with tab_ts1:
        # Rolling stats
        w = st.slider("Fenêtre glissante (jours/points)", 3, min(90, len(ts_series)//3), 7)
        roll_mean = ts_series.rolling(w, center=True).mean()
        roll_std  = ts_series.rolling(w, center=True).std()

        fig_ts = go.Figure()
        fig_ts.add_trace(go.Scatter(x=ts_index, y=ts_series, name="Valeurs", opacity=0.5,
                                     line=dict(color="#a8b3c0", width=1)))
        fig_ts.add_trace(go.Scatter(x=ts_index, y=roll_mean, name=f"Moy. {w}pts",
                                     line=dict(color="#0066ff", width=2.5)))
        fig_ts.add_trace(go.Scatter(
            x=list(ts_index) + list(ts_index)[::-1],
            y=list(roll_mean + 2*roll_std) + list((roll_mean - 2*roll_std).iloc[::-1]),
            fill="toself", fillcolor="rgba(0,102,255,0.06)",
            line=dict(color="rgba(0,0,0,0)"), name="Intervalle ±2σ"
        ))
        PT(fig_ts, 400)
        fig_ts.update_layout(title=f"{ts_col_v} — Série temporelle avec tendance glissante")
        st.plotly_chart(fig_ts, use_container_width=True)

        # Returns / variations
        pct_chg = ts_series.pct_change() * 100
        fig_var = go.Figure()
        colors_v = ["#00875a" if v >= 0 else "#de3618" for v in pct_chg.fillna(0)]
        fig_var.add_trace(go.Bar(x=ts_index, y=pct_chg, marker_color=colors_v,
                                  opacity=0.75, name="Variation %"))
        PT(fig_var, 260)
        fig_var.update_layout(title="Variations périodiques (%)", yaxis_ticksuffix="%")
        st.plotly_chart(fig_var, use_container_width=True)

    with tab_ts2:
        try:
            from statsmodels.tsa.seasonal import seasonal_decompose
            period_d = st.slider("Période de saisonnalité", 2, min(52, len(ts_series)//3), 7)
            decomp = seasonal_decompose(ts_series.dropna(), model="additive", period=period_d, extrapolate_trend="freq")

            fig_dec = make_subplots(rows=4, cols=1, shared_xaxes=True,
                                     subplot_titles=["Série originale","Tendance","Saisonnalité","Résidus"],
                                     vertical_spacing=0.05, row_heights=[0.3,0.25,0.25,0.2])

            idx_dec = ts_index[:len(decomp.observed)]
            for row, data, color in [
                (1, decomp.observed, "#0066ff"),
                (2, decomp.trend,    "#00875a"),
                (3, decomp.seasonal, "#b85c00"),
                (4, decomp.resid,    "#de3618"),
            ]:
                if row == 4:
                    clrs_r = ["#de3618" if v < 0 else "#0066ff" for v in data.fillna(0)]
                    fig_dec.add_trace(go.Bar(x=idx_dec, y=data, marker_color=clrs_r, opacity=0.7), row=row, col=1)
                else:
                    fig_dec.add_trace(go.Scatter(x=idx_dec, y=data, line=dict(color=color, width=1.8)), row=row, col=1)

            PT(fig_dec, 620)
            fig_dec.update_layout(showlegend=False,
                                   title=f"Décomposition saisonnière — période={period_d}")
            st.plotly_chart(fig_dec, use_container_width=True)

        except ImportError:
            st.info("statsmodels requis : `pip install statsmodels`")
        except Exception as e:
            st.warning(f"Décomposition impossible : {e}. Essayez une période différente.")

    with tab_ts3:
        # Z-score anomaly detection on time series
        z_thresh = st.slider("Seuil Z-Score", 1.5, 4.0, 2.5, 0.1)
        roll_m2 = ts_series.rolling(14, center=True, min_periods=1).mean()
        roll_s2 = ts_series.rolling(14, center=True, min_periods=1).std().fillna(1)
        z_scores = ((ts_series - roll_m2) / roll_s2).abs()
        anomaly_mask = z_scores > z_thresh

        fig_anom_ts = go.Figure()
        fig_anom_ts.add_trace(go.Scatter(x=ts_index, y=ts_series, name="Série",
                                          line=dict(color="#a8b3c0", width=1.5)))
        fig_anom_ts.add_trace(go.Scatter(
            x=ts_index[anomaly_mask], y=ts_series[anomaly_mask],
            mode="markers", name="Anomalies",
            marker=dict(color="#de3618", size=10, symbol="x", line=dict(width=2))
        ))
        fig_anom_ts.add_trace(go.Scatter(x=ts_index, y=roll_m2 + z_thresh*roll_s2,
                                          line=dict(color="#de3618", dash="dot", width=1),
                                          name=f"Seuil +{z_thresh}σ", opacity=0.7))
        fig_anom_ts.add_trace(go.Scatter(x=ts_index, y=roll_m2 - z_thresh*roll_s2,
                                          line=dict(color="#de3618", dash="dot", width=1),
                                          name=f"Seuil -{z_thresh}σ", opacity=0.7))
        PT(fig_anom_ts, 400)
        fig_anom_ts.update_layout(title=f"Anomalies temporelles (Z > {z_thresh}) — {anomaly_mask.sum()} détectées")
        st.plotly_chart(fig_anom_ts, use_container_width=True)

        n_anom = anomaly_mask.sum()
        anom_pct = n_anom / len(ts_series) * 100
        c1t, c2t, c3t = st.columns(3)
        for ct, val, lbl, clr in [
            (c1t, str(n_anom), "Anomalies détectées", "#de3618" if n_anom > 0 else "#00875a"),
            (c2t, f"{anom_pct:.1f}%", "% de la série", "#b85c00"),
            (c3t, f"{z_scores.max():.2f}σ", "Z-Score maximum", "#0066ff"),
        ]:
            with ct:
                st.markdown(f"""<div class="kpi-card" style="--kpi-color:{clr}">
                <div class="kpi-value" style="font-size:1.5rem;">{val}</div>
                <div class="kpi-label">{lbl}</div></div>""", unsafe_allow_html=True)

    with tab_ts4:
        horizon_ts = st.slider("Horizon de prévision (points)", 5, min(60, len(ts_series)//3), 20)

        try:
            from sklearn.ensemble import GradientBoostingRegressor as GBR_ts
            from sklearn.preprocessing import StandardScaler as SS_ts

            s_clean = ts_series.dropna().reset_index(drop=True)
            n_ts = len(s_clean)

            # Feature engineering for time series
            lags = [1, 2, 3, 5, 7, 14]
            feat_dict = {}
            for lag in lags:
                feat_dict[f"lag_{lag}"] = s_clean.shift(lag)
            feat_dict["roll_mean_7"] = s_clean.rolling(7).mean()
            feat_dict["roll_std_7"]  = s_clean.rolling(7).std()
            feat_dict["roll_mean_14"]= s_clean.rolling(14).mean()
            feat_dict["trend"]       = np.arange(n_ts)

            feat_ts_df = pd.DataFrame(feat_dict)
            feat_ts_df["target"] = s_clean
            feat_ts_df = feat_ts_df.dropna()

            X_ts = feat_ts_df.drop(columns=["target"]).values
            y_ts = feat_ts_df["target"].values

            split_ts = int(len(X_ts) * 0.8)
            X_tr_ts, X_te_ts = X_ts[:split_ts], X_ts[split_ts:]
            y_tr_ts, y_te_ts = y_ts[:split_ts], y_ts[split_ts:]

            sc_ts = SS_ts()
            X_tr_ts_sc = sc_ts.fit_transform(X_tr_ts)
            X_te_ts_sc = sc_ts.transform(X_te_ts)

            mdl_ts = GBR_ts(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=42)
            mdl_ts.fit(X_tr_ts_sc, y_tr_ts)
            y_te_pred_ts = mdl_ts.predict(X_te_ts_sc)

            from sklearn.metrics import mean_absolute_percentage_error, r2_score as r2_ts
            mape_ts = mean_absolute_percentage_error(y_te_ts, y_te_pred_ts) * 100
            r2_ts_v = r2_ts(y_te_ts, y_te_pred_ts)

            # Future forecast (recursive)
            history = list(s_clean.values)
            future_preds = []
            for step in range(horizon_ts):
                n_h = len(history)
                feat_row = {}
                for lag in lags:
                    feat_row[f"lag_{lag}"] = history[-lag] if n_h >= lag else history[0]
                feat_row["roll_mean_7"]  = np.mean(history[-7:]) if n_h >= 7 else np.mean(history)
                feat_row["roll_std_7"]   = np.std(history[-7:]) if n_h >= 7 else np.std(history)
                feat_row["roll_mean_14"] = np.mean(history[-14:]) if n_h >= 14 else np.mean(history)
                feat_row["trend"]        = n_ts + step

                X_fut = sc_ts.transform(np.array(list(feat_row.values())).reshape(1, -1))
                pred_fut = mdl_ts.predict(X_fut)[0]
                future_preds.append(pred_fut)
                history.append(pred_fut)

            # Confidence intervals (bootstrap-style via noise)
            noise_level = np.std(y_te_ts - y_te_pred_ts)
            future_upper = np.array(future_preds) + 1.96 * noise_level * np.sqrt(np.arange(1, horizon_ts+1))
            future_lower = np.array(future_preds) - 1.96 * noise_level * np.sqrt(np.arange(1, horizon_ts+1))

            # Build time index for future
            if hasattr(ts_index, "iloc"):
                last_dt = ts_index.iloc[-1]
                try:
                    freq_delta = (ts_index.iloc[-1] - ts_index.iloc[-2])
                    future_idx = [last_dt + freq_delta * (i+1) for i in range(horizon_ts)]
                except:
                    future_idx = list(range(len(ts_index), len(ts_index) + horizon_ts))
            else:
                future_idx = list(range(len(ts_index), len(ts_index) + horizon_ts))

            # Plot
            fig_fc = go.Figure()
            fig_fc.add_trace(go.Scatter(x=ts_index, y=ts_series, name="Historique",
                                         line=dict(color="#a8b3c0", width=1.5)))
            # Test fit
            test_idx_ts = ts_index[len(ts_index)-len(y_te_ts):]
            fig_fc.add_trace(go.Scatter(x=test_idx_ts, y=y_te_pred_ts,
                                         line=dict(color="#00875a", width=1.5, dash="dot"),
                                         name=f"Validation (MAPE={mape_ts:.1f}%)"))
            # Future CI
            fig_fc.add_trace(go.Scatter(
                x=list(future_idx) + list(future_idx)[::-1],
                y=list(future_upper) + list(future_lower)[::-1],
                fill="toself", fillcolor="rgba(0,102,255,0.08)",
                line=dict(color="rgba(0,0,0,0)"), name="IC 95%"
            ))
            fig_fc.add_trace(go.Scatter(x=future_idx, y=future_preds,
                                         line=dict(color="#0066ff", width=2.5),
                                         name=f"Prévision {horizon_ts} pts"))

            # Separator
            fig_fc.add_vline(
                x=ts_index.iloc[-1] if hasattr(ts_index,"iloc") else ts_index[-1],
                line=dict(color="#6b7a8d", dash="dash", width=1)
            )
            PT(fig_fc, 460)
            fig_fc.update_layout(title=f"Prévision {horizon_ts} points — R²={r2_ts_v:.3f} | MAPE={mape_ts:.1f}%")
            st.plotly_chart(fig_fc, use_container_width=True)

            # Metrics
            m1t, m2t, m3t = st.columns(3)
            for ct, val, lbl, clr in [
                (m1t, f"{r2_ts_v:.3f}", "R² (test)", "#0066ff"),
                (m2t, f"{mape_ts:.1f}%", "MAPE", "#00875a" if mape_ts < 10 else "#b85c00"),
                (m3t, f"{noise_level:.3f}", "Erreur std", "#6200ea"),
            ]:
                with ct:
                    st.markdown(f"""<div class="kpi-card" style="--kpi-color:{clr}">
                    <div class="kpi-value" style="font-size:1.5rem;">{val}</div>
                    <div class="kpi-label">{lbl}</div></div>""", unsafe_allow_html=True)

            # Export forecast
            df_fc = pd.DataFrame({"Periode": future_idx, "Prévision": future_preds,
                                   "Borne_inf_95": future_lower, "Borne_sup_95": future_upper})
            st.download_button("⬇ Télécharger les prévisions (.csv)",
                               df_fc.to_csv(index=False).encode(),
                               "axiom_forecast.csv", "text/csv")

        except Exception as e:
            st.error(f"Erreur prévision : {e}")

# ════════════════════════════════════════════════════════════════
# PAGE: MONITORING / DÉRIVE
# ════════════════════════════════════════════════════════════════
elif page == "🔎 Monitoring":
    st.markdown("""<div style="font-family:'Playfair Display',serif;font-size:2rem;
    font-weight:900;color:#0d1117;margin-bottom:4px;">Monitoring & Dérive des données</div>""",
    unsafe_allow_html=True)
    st.markdown("""<div style="font-size:0.82rem;color:#6b7a8d;margin-bottom:24px;">
    Comparez un nouveau dataset au dataset de référence pour détecter les dérives
    (data drift) qui pourraient dégrader les performances du modèle.</div>""",
    unsafe_allow_html=True)

    st.markdown("""<div class="ai-explain">
    <div class="ai-label">◆ Pourquoi le monitoring est crucial</div>
    Un modèle entraîné sur des données passées peut se dégrader si les nouvelles données
    changent (nouveau comportement client, changement de marché, données erronées...).
    Le monitoring détecte ces dérives <strong>avant</strong> que vos prédictions ne se trompent.
    </div>""", unsafe_allow_html=True)

    col_ref, col_new = st.columns(2)
    with col_ref:
        st.markdown(f"""<div class="kpi-card" style="--kpi-color:#00875a">
        <div class="kpi-label">Dataset de référence (entraînement)</div>
        <div style="font-size:0.85rem;color:#3a4455;margin-top:6px;">
          {df.shape[0]:,} lignes · {df.shape[1]} colonnes<br>
          <em>{st.session_state.df_name}</em>
        </div></div>""", unsafe_allow_html=True)

    with col_new:
        drift_file = st.file_uploader("Nouveau dataset à comparer",
                                       type=["csv","xlsx"], label_visibility="collapsed",
                                       key="drift_upload")
        if drift_file:
            try:
                ext_d = drift_file.name.rsplit(".",1)[-1]
                df_new_drift = pd.read_csv(io.BytesIO(drift_file.read())) if ext_d == "csv" \
                               else pd.read_excel(io.BytesIO(drift_file.read()))
                st.session_state["drift_df"] = df_new_drift
                st.success(f"✓ {drift_file.name} chargé")
            except Exception as e:
                st.error(str(e))

    # Use a split of the current dataset as demo if no new file
    if "drift_df" not in st.session_state or st.session_state["drift_df"] is None:
        if st.button("🎭 Simuler une dérive (demo)", type="secondary"):
            # Add artificial drift to second half
            df_drift_demo = df.copy()
            num_cols_d = df_drift_demo.select_dtypes(include=np.number).columns.tolist()
            for c in num_cols_d[:3]:
                df_drift_demo[c] = df_drift_demo[c] * np.random.uniform(1.15, 1.45)
            st.session_state["drift_df"] = df_drift_demo.tail(len(df)//2)
            st.rerun()
        else:
            st.info("Uploadez un nouveau dataset ou cliquez sur 'Simuler une dérive' pour voir un exemple.")
            st.stop()

    df_drift = st.session_state["drift_df"]

    st.markdown('<hr class="section-sep">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Résultats du monitoring</div>', unsafe_allow_html=True)

    # Compare distributions for numeric columns
    num_ref = df.select_dtypes(include=np.number).columns.tolist()
    num_new = df_drift.select_dtypes(include=np.number).columns.tolist()
    common_cols = list(set(num_ref) & set(num_new))[:8]

    drift_report = []
    for col_d in common_cols:
        ref_s = df[col_d].dropna()
        new_s = df_drift[col_d].dropna()

        # Statistical tests
        try:
            from scipy import stats as sp_drift
            stat_ks, p_ks = sp_drift.ks_2samp(ref_s, new_s)
        except:
            stat_ks, p_ks = 0, 1.0

        # PSI (Population Stability Index)
        try:
            bins = np.percentile(ref_s, np.linspace(0, 100, 11))
            bins[0], bins[-1] = -np.inf, np.inf
            ref_pct = np.histogram(ref_s, bins=bins)[0] / len(ref_s) + 1e-9
            new_pct = np.histogram(new_s, bins=bins)[0] / len(new_s) + 1e-9
            psi = np.sum((ref_pct - new_pct) * np.log(ref_pct / new_pct))
        except:
            psi = 0

        mean_shift = (new_s.mean() - ref_s.mean()) / (ref_s.std() + 1e-9)
        std_ratio   = new_s.std() / (ref_s.std() + 1e-9)

        severity = "🟢 Stable" if psi < 0.1 and p_ks > 0.05 else \
                   "🟡 Attention" if psi < 0.2 else "🔴 Dérive critique"

        drift_report.append({
            "Variable": col_d,
            "Moy. Réf.": f"{ref_s.mean():.3f}",
            "Moy. Nouveau": f"{new_s.mean():.3f}",
            "Shift (σ)": f"{mean_shift:.2f}",
            "Ratio Std": f"{std_ratio:.2f}",
            "PSI": f"{psi:.4f}",
            "p-value (KS)": f"{p_ks:.4f}",
            "Statut": severity,
        })

    drift_df_report = pd.DataFrame(drift_report)
    st.dataframe(drift_df_report, use_container_width=True, hide_index=True)

    # Global drift score
    n_critical = sum(1 for r in drift_report if "critique" in r["Statut"])
    n_warning  = sum(1 for r in drift_report if "Attention" in r["Statut"])
    global_health = 100 - (n_critical * 25 + n_warning * 10)

    health_color = "#00875a" if global_health > 70 else "#b85c00" if global_health > 40 else "#de3618"
    health_label = "Stable" if global_health > 70 else "Attention requise" if global_health > 40 else "Dérive critique"

    c1d, c2d, c3d, c4d = st.columns(4)
    for ct, val, lbl, clr in [
        (c1d, f"{global_health}%", "Santé globale", health_color),
        (c2d, str(n_critical), "Dérives critiques", "#de3618"),
        (c3d, str(n_warning), "Alertes", "#b85c00"),
        (c4d, health_label, "Statut modèle", health_color),
    ]:
        with ct:
            st.markdown(f"""<div class="kpi-card" style="--kpi-color:{clr}">
            <div class="kpi-value" style="font-size:1.4rem;">{val}</div>
            <div class="kpi-label">{lbl}</div></div>""", unsafe_allow_html=True)

    # Distribution comparison charts
    st.markdown('<div class="section-title" style="font-size:1.1rem;margin-top:20px;">Comparaison des distributions</div>', unsafe_allow_html=True)
    drift_cols_show = st.multiselect("Variables à comparer", common_cols, default=common_cols[:4])

    if drift_cols_show:
        n_dcols = min(2, len(drift_cols_show))
        for i in range(0, len(drift_cols_show), n_dcols):
            batch_d = drift_cols_show[i:i+n_dcols]
            chart_cols_d = st.columns(len(batch_d))
            for j, col_d in enumerate(batch_d):
                with chart_cols_d[j]:
                    fig_drf = go.Figure()
                    fig_drf.add_trace(go.Histogram(x=df[col_d].dropna(), name="Référence",
                                                    opacity=0.65, nbinsx=30,
                                                    marker_color="#0066ff"))
                    fig_drf.add_trace(go.Histogram(x=df_drift[col_d].dropna(), name="Nouveau",
                                                    opacity=0.65, nbinsx=30,
                                                    marker_color="#de3618"))
                    PT(fig_drf, 260)
                    fig_drf.update_layout(barmode="overlay",
                                          title=col_d,
                                          margin=dict(l=0,r=0,t=36,b=0))
                    st.plotly_chart(fig_drf, use_container_width=True)

    # AI explanation of drift
    if n_critical > 0 or n_warning > 0:
        drifted_vars = [r["Variable"] for r in drift_report if "Stable" not in r["Statut"]]
        with st.spinner("Analyse de la dérive..."):
            drift_expl = ai_explain(f"""
Explique en français simple (120 mots max) ce que signifie cette dérive de données pour
le modèle {best} entraîné pour prédire '{target}'.

Variables avec dérive détectée : {", ".join(drifted_vars)}
Dérives critiques : {n_critical} | Alertes : {n_warning}
Santé globale : {global_health}%

Explique :
1. Ce que cette dérive signifie concrètement
2. Quel impact elle peut avoir sur les prédictions
3. Ce qu'il faut faire immédiatement

Sois direct et actionnable. Commence directement.
""", cache_key=f"drift_{global_health}_{n_critical}")

        style = "ai-critical" if n_critical > 0 else "ai-explain"
        st.markdown(f"""<div class="ai-explain {style}">
        <div class="ai-label">{'⚠ Alerte dérive' if n_critical > 0 else '◆ Analyse dérive'}</div>
        {drift_expl.replace(chr(10), "<br>")}
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""<div class="ai-explain ai-success">
        <div class="ai-label">✓ Aucune dérive significative</div>
        Les distributions du nouveau dataset sont cohérentes avec les données d'entraînement.
        Le modèle devrait maintenir ses performances.
        </div>""", unsafe_allow_html=True)

'''

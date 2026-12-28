# ETF & Stock Challenge 2027 – Equipo Marconi

Dashboard automatizado para la competencia interna de carteras de **5 activos equiponderados (20% c/u)** entre los IFAs y Oficiales de **Equipo Marconi**.

## Estructura del Repositorio

* `data/apertura_2027.xlsx`: Excel exportado directamente desde Microsoft Forms para el **Torneo Apertura (S1)**.
* `data/clausura_2027.xlsx`: Excel exportado desde Microsoft Forms para el **Torneo Clausura (S2)** (se agrega en julio).
* `config.json`: Fechas de corte de Apertura y Clausura, tasa libre de riesgo y lista de benchmarks (`SPY`, `QQQ`, `ACWI`, `ARGT`, `EEM`).
* `update_data.py`: Script en Python que lee los Excel de Microsoft Forms, descarga precios ajustados desde Yahoo Finance (`yfinance`), calcula Retorno Total, Retorno Semanal, Ratio de Sharpe, Max Drawdown, Alfa vs SPY, Copa de Oficiales y Tabla Anual compuesta, y genera `dashboard_data.json`.
* `index.html`: Frontend ejecutivo standalone listo para GitHub Pages.
* `.github/workflows/update_challenge.yml`: Automatización diaria al cierre de mercado de EE.UU. (18:30 hs ART) y ante cada actualización de `data/`.

## Cómo actualizar participantes

1. Descargá el Excel actualizado desde **Microsoft Forms > Respuestas > Abrir en Excel**.
2. Reemplazá el archivo `data/apertura_2027.xlsx` en el repositorio (sin necesidad de renombrar columnas).
3. Al hacer `git push`, GitHub Actions ejecuta `update_data.py` automáticamente y actualiza la web en menos de 1 minuto.

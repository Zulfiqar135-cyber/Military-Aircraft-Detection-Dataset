import base64
import hashlib
import json
import mimetypes
import os
import re
from importlib import import_module
from io import BytesIO
from math import inf, nan
from pathlib import Path
pd = import_module('pandas')
go = import_module('plotly.graph_objects')
st = import_module('streamlit')

px = import_module('plotly.express')


st.set_page_config(
    page_title='Aero Intel | Dataset Mission Control',
    page_icon=':material/radar:',
    layout='wide',
    initial_sidebar_state='expanded',
)


DATA_FILE = Path(__file__).resolve().with_name('labels_with_split.csv')
IMAGE_DIR = Path(
    os.environ.get('AIRCRAFT_IMAGES_DIR', str(DATA_FILE.parent / 'images'))
).expanduser()
MODEL_PATH = Path(
    os.environ.get('AIRCRAFT_MODEL_PATH', str(DATA_FILE.parent / 'models' / 'aircraft.pt'))
).expanduser()
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.webp')
REQUIRED_COLUMNS = {
    'filename', 'width', 'height', 'class', 'xmin', 'ymin', 'xmax', 'ymax', 'split'
}
PALETTES = {
    'Cyberpunk': {
        'cyan': '#00E5FF',
        'pink': '#FF2BD6',
        'violet': '#9B5CFF',
        'lime': '#B8FF3B',
        'amber': '#FFB000',
    },
    'Aurora': {
        'cyan': '#2DE2E6',
        'pink': '#FF6EC7',
        'violet': '#A78BFA',
        'lime': '#53F3C3',
        'amber': '#F9F871',
    },
    'Arcade': {
        'cyan': '#00F0FF',
        'pink': '#FF3D81',
        'violet': '#7B61FF',
        'lime': '#A8FF00',
        'amber': '#FF9F1C',
    },
}
THEMES = {
    'Neon': {
        'paper_bgcolor': 'rgba(0, 0, 0, 0)',
        'plot_bgcolor': 'rgba(0, 0, 0, 0)',
        'font_color': '#E2E8F0',
        'grid_color': 'rgba(148, 163, 184, 0.18)',
    },
    'Midnight': {
        'paper_bgcolor': '#0B1220',
        'plot_bgcolor': '#111827',
        'font_color': '#E5E7EB',
        'grid_color': 'rgba(148, 163, 184, 0.22)',
    },
    'Light': {
        'paper_bgcolor': '#FFFFFF',
        'plot_bgcolor': '#F8FAFC',
        'font_color': '#0F172A',
        'grid_color': 'rgba(71, 85, 105, 0.2)',
    },
}


@st.cache_data(show_spinner='Loading aircraft labels and checking bounding boxes...')
def load_labels(filepath: str, file_mtime_ns: int) -> pd.DataFrame:
    labels = pd.read_csv(filepath)
    missing_columns = sorted(REQUIRED_COLUMNS - set(labels.columns))
    if missing_columns:
        raise ValueError(
            'The labels CSV is missing required columns: '
            + ', '.join(missing_columns)
        )
    if labels.empty:
        raise ValueError('The labels CSV has a header but contains no annotation rows.')

    labels = labels.copy()
    labels['filename'] = labels['filename'].astype('string').str.strip()
    labels['class'] = labels['class'].astype('string').str.strip()
    labels['split'] = (
        labels['split'].astype('string').str.strip().str.lower()
        .replace({'val': 'validation'})
    )
    numeric_columns = [
        'width', 'height', 'xmin', 'ymin', 'xmax', 'ymax'
    ]
    for column in numeric_columns:
        labels[column] = pd.to_numeric(labels[column], errors='coerce')

    labels['bbox_valid'] = (
        labels['filename'].notna()
        & labels['filename'].ne('')
        & labels['class'].notna()
        & labels['class'].ne('')
        & labels['split'].notna()
        & labels['split'].ne('')
        & labels['width'].gt(0)
        & labels['height'].gt(0)
        & labels['xmin'].ge(0)
        & labels['ymin'].ge(0)
        & labels['xmax'].gt(labels['xmin'])
        & labels['ymax'].gt(labels['ymin'])
        & labels['xmax'].le(labels['width'])
        & labels['ymax'].le(labels['height'])
    ).fillna(False)
    labels['bbox_width'] = labels['xmax'] - labels['xmin']
    labels['bbox_height'] = labels['ymax'] - labels['ymin']
    image_area = labels['width'] * labels['height']
    labels['bbox_area_pct'] = (
        labels['bbox_width'] * labels['bbox_height'] / image_area * 100
    ).where(image_area.gt(0))
    labels['bbox_aspect_ratio'] = (
        labels['bbox_width'] / labels['bbox_height']
    ).where(labels['bbox_height'].gt(0))
    labels['target_scale'] = pd.cut(
        labels['bbox_area_pct'],
        bins=[-inf, 1, 10, inf],
        labels=['Small (<1%)', 'Medium (1-10%)', 'Large (>10%)'],
        right=False,
    )
    return labels


def style_chart(figure, theme_name, colors):
    theme = THEMES[theme_name]
    figure.update_layout(
        colorway=colors,
        paper_bgcolor=theme['paper_bgcolor'],
        plot_bgcolor=theme['plot_bgcolor'],
        font={'family': 'Inter, sans-serif', 'color': theme['font_color']},
        margin={'l': 18, 'r': 18, 't': 58, 'b': 22},
    )
    figure.update_xaxes(gridcolor=theme['grid_color'], zerolinecolor=theme['grid_color'])
    figure.update_yaxes(gridcolor=theme['grid_color'], zerolinecolor=theme['grid_color'])
    figure.update_annotations(font_color=theme['font_color'])
    return figure


def find_local_image(image_id: str) -> Path | None:
    if Path(image_id).name != image_id:
        return None
    image_path = Path(image_id)
    candidates = (
        [IMAGE_DIR / image_id]
        if image_path.suffix.lower() in IMAGE_EXTENSIONS
        else [IMAGE_DIR / f'{image_id}{extension}' for extension in IMAGE_EXTENSIONS]
    )
    return next((candidate for candidate in candidates if candidate.is_file()), None)


@st.cache_resource
def load_aircraft_detector(model_path: str, model_mtime_ns: int):
    ultralytics = import_module('ultralytics')
    return ultralytics.YOLO(model_path)


try:
    source_mtime_ns = DATA_FILE.stat().st_mtime_ns
    labels_all = load_labels(str(DATA_FILE), source_mtime_ns)
except FileNotFoundError:
    st.error(f'Labels CSV not found: `{DATA_FILE}`. Place `labels_with_split.csv` beside this app.')
    st.stop()
except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, ValueError, OSError) as error:
    st.error(f'Could not load the aircraft labels: {error}')
    st.stop()


st.sidebar.markdown('## AEROVIEW')
st.sidebar.caption('LABEL INTELLIGENCE · LOCAL DATA')
st.sidebar.divider()
st.sidebar.markdown('### Filter your dataset')

split_order = ['train', 'validation', 'test']
available_splits = sorted(
    labels_all['split'].dropna().unique(),
    key=lambda value: (split_order.index(value) if value in split_order else len(split_order), value),
)
available_classes = sorted(labels_all['class'].dropna().unique())
st.session_state.setdefault('aero_splits_v2', available_splits)
st.session_state.setdefault('aero_classes_v2', [])
selected_splits = st.sidebar.multiselect(
    'Dataset split',
    options=available_splits,
    key='aero_splits_v2',
)
selected_classes = st.sidebar.multiselect(
    'Aircraft classes',
    options=available_classes,
    placeholder='All classes',
    key='aero_classes_v2',
    help='Leave blank to include all aircraft classes.',
)
class_search = st.sidebar.text_input(
    'Search class names',
    placeholder='Try F16, Mi28, C130...',
    key='aero_class_search_v2',
)
top_n = st.sidebar.slider(
    'Classes shown in rankings',
    min_value=5,
    max_value=30,
    value=15,
    step=5,
    key='aero_top_n_v2',
)


def reset_filters():
    st.session_state['aero_splits_v2'] = available_splits
    st.session_state['aero_classes_v2'] = []
    st.session_state['aero_class_search_v2'] = ''


st.sidebar.button(
    'Reset filters',
    icon=':material/filter_alt_off:',
    on_click=reset_filters,
    width='stretch',
    key='aero_reset_filters',
)
with st.sidebar.expander('Look & feel', expanded=False):
    palette_name = st.segmented_control(
        'Accent palette',
        options=list(PALETTES),
        default='Cyberpunk',
        required=True,
        key='aero_palette',
    )
    theme_name = st.segmented_control(
        'Chart theme',
        options=list(THEMES),
        default='Neon',
        required=True,
        key='aero_theme',
    )
    glow_enabled = st.toggle('Animated glow', value=True, key='aero_glow')
    glow_strength = st.slider(
        'Glow intensity',
        min_value=1,
        max_value=3,
        value=2,
        disabled=not glow_enabled,
        key='aero_glow_strength',
    )

palette = PALETTES[palette_name]
glow_alpha = ('10', '1F', '33')[glow_strength - 1] if glow_enabled else '00'
glow_duration = (8, 5, 3)[glow_strength - 1]
st.html(
    f"""
    <style>
    @keyframes signal-shift {{
        0% {{ background-position: 0% 50%; }}
        50% {{ background-position: 100% 50%; }}
        100% {{ background-position: 0% 50%; }}
    }}
    @keyframes orbital-pulse {{
        0%, 100% {{ opacity: .58; transform: translateY(-50%) scale(1); }}
        50% {{ opacity: .92; transform: translateY(-50%) scale(1.025); }}
    }}
    .stApp {{
        background:
            radial-gradient(ellipse at 86% -12%, {palette['violet']}{glow_alpha}, transparent 40%),
            radial-gradient(ellipse at 12% 5%, {palette['cyan']}12, transparent 34%),
            radial-gradient(ellipse at 50% 115%, {palette['pink']}08, transparent 38%),
            linear-gradient(135deg, #080B14 0%, #09101C 55%, #0B0D18 100%);
        background-size: 200% 200%, 100% 100%, 100% 100%, 100% 100%;
        animation: signal-shift {glow_duration * 4}s ease-in-out infinite;
    }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stSidebar"] {{
        background:
            radial-gradient(circle at 18% 2%, {palette['cyan']}10, transparent 26%),
            linear-gradient(180deg, #0E1422 0%, #090D17 100%);
        border-right: 1px solid {palette['cyan']}22;
        box-shadow: 12px 0 40px #00000018;
    }}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {{
        color: {palette['cyan']};
        font-size: 1.05rem;
        letter-spacing: .14em;
        text-shadow: 0 0 18px {palette['cyan']}33;
    }}
    div[data-testid="stMetric"] {{
        background: linear-gradient(145deg, rgba(18, 28, 45, .96), rgba(8, 14, 25, .94));
        border: 1px solid {palette['cyan']}1F;
        border-radius: 18px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 14px 38px #00000038, inset 0 1px 0 #FFFFFF08;
        backdrop-filter: blur(14px);
        transition: transform 180ms ease, border-color 180ms ease, box-shadow 180ms ease;
    }}
    div[data-testid="stMetric"]:hover {{
        transform: translateY(-3px);
        border-color: {palette['cyan']}78;
        box-shadow: 0 16px 42px #00000048, 0 0 24px {palette['cyan']}{glow_alpha};
    }}
    div[data-testid="stMetric"] [data-testid="stMetricLabel"] {{
        color: #AAB8CC;
        letter-spacing: .02em;
    }}
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
        color: #F8FBFF;
        text-shadow: 0 0 20px {palette['cyan']}24;
    }}
    .aero-hero {{
        position: relative;
        overflow: hidden;
        margin: .4rem 0 1.2rem;
        padding: clamp(1.4rem, 3vw, 2.4rem);
        border: 1px solid {palette['cyan']}36;
        border-radius: 24px;
        background:
            radial-gradient(circle at 84% 45%, {palette['violet']}2E, transparent 29%),
            radial-gradient(circle at 64% 20%, {palette['cyan']}12, transparent 24%),
            linear-gradient(115deg, rgba(16, 26, 43, .98) 0%, rgba(14, 20, 33, .96) 54%, rgba(31, 20, 45, .98) 100%);
        box-shadow: 0 24px 70px #00000048, inset 0 1px 0 #FFFFFF0A;
        backdrop-filter: blur(18px);
    }}
    .aero-hero:after {{
        content: "";
        position: absolute;
        width: 270px;
        height: 270px;
        right: 4%;
        top: 50%;
        border: 1px solid {palette['cyan']}55;
        border-radius: 50%;
        transform: translateY(-50%);
        box-shadow:
            0 0 0 24px {palette['cyan']}0A,
            0 0 0 58px {palette['pink']}08,
            0 0 50px {palette['violet']}22;
        pointer-events: none;
        animation: orbital-pulse {glow_duration * 2}s ease-in-out infinite;
    }}
    .aero-kicker {{
        color: {palette['cyan']};
        font: 700 .72rem/1.2 sans-serif;
        letter-spacing: .18em;
        text-transform: uppercase;
    }}
    .aero-hero h1 {{
        max-width: 700px;
        margin: .75rem 0 .45rem;
        color: #F7FAFF;
        font: 800 clamp(1.8rem, 4vw, 3.1rem)/1.02 sans-serif;
        letter-spacing: -.04em;
    }}
    .aero-hero h1 span {{ color: {palette['cyan']}; }}
    .aero-hero p {{
        max-width: 620px;
        margin: 0;
        color: #A7B3C7;
        font-size: .98rem;
        line-height: 1.6;
    }}
    .aero-hero-badge {{
        display: inline-flex;
        margin-top: 1.1rem;
        padding: .42rem .7rem;
        color: #C4F1F4;
        border: 1px solid {palette['cyan']}44;
        border-radius: 999px;
        background: {palette['cyan']}0D;
        font: 700 .68rem/1 sans-serif;
        letter-spacing: .1em;
        text-transform: uppercase;
    }}
    [data-testid="stRadio"] > div {{ gap: .55rem; }}
    [data-testid="stRadio"] label {{
        padding: .6rem .9rem;
        border: 1px solid #29364A;
        border-radius: 999px;
        background: #101725;
    }}
    [data-testid="stRadio"] label:has(input:checked) {{
        border-color: {palette['cyan']}99;
        background: {palette['cyan']}14;
    }}
    [data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {{
        border: 1px solid #202D40;
        border-radius: 16px;
        overflow: hidden;
        background: #0D1420;
    }}
    div[data-testid="stButton"] > button,
    div[data-testid="stDownloadButton"] > button {{
        border-radius: 10px;
        transition: transform 150ms ease, border-color 150ms ease;
    }}
    div[data-testid="stButton"] > button:hover,
    div[data-testid="stDownloadButton"] > button:hover {{
        transform: translateY(-1px);
        border-color: {palette['cyan']};
    }}
    @media (prefers-reduced-motion: reduce) {{
        div[data-testid="stMetric"], div[data-testid="stButton"] > button {{
            transition: none;
        }}
    }}
    </style>
    """
)

filter_mask = labels_all['split'].isin(selected_splits)
if selected_classes:
    filter_mask &= labels_all['class'].isin(selected_classes)
if class_search.strip():
    filter_mask &= labels_all['class'].str.contains(
        class_search.strip(), case=False, regex=False, na=False
    )
df = labels_all.loc[filter_mask].copy()

if df.empty:
    st.warning('No annotations match these filters. Try another class, split, or search.')
    st.stop()

valid_boxes = df.loc[df['bbox_valid']].copy()
total_boxes = len(df)
total_images = int(df['filename'].nunique())
class_count = int(df['class'].nunique())
split_count = int(df['split'].nunique())
invalid_boxes = int((~df['bbox_valid']).sum())
median_area = valid_boxes['bbox_area_pct'].median()
colors = [palette[key] for key in ('cyan', 'pink', 'violet', 'lime', 'amber')]

split_summary = (
    df.groupby('split', observed=True)
    .agg(Annotations=('filename', 'size'), Images=('filename', 'nunique'))
    .reset_index()
)
split_summary['Annotations per image'] = (
    split_summary['Annotations'] / split_summary['Images'].replace(0, nan)
)
class_summary = (
    df.groupby('class', observed=True)
    .agg(Annotations=('filename', 'size'), Images=('filename', 'nunique'))
    .sort_values('Annotations', ascending=False)
)
top_classes = class_summary.head(top_n).reset_index()

st.html(
    f"""
    <section class="aero-hero">
        <div class="aero-kicker">AEROVIEW · LABEL INTELLIGENCE · {palette_name.upper()} SIGNAL</div>
        <h1>Aircraft data,<br><span>in sharp focus.</span></h1>
        <p>Explore every label, compare dataset balance, and inspect bounding boxes.
        Your filters update the whole workspace as you go.</p>
        <div class="aero-hero-badge">● &nbsp; {total_boxes:,} annotations in this view</div>
    </section>
    """
)
st.caption(
    f'Source: `{DATA_FILE.name}` · {DATA_FILE.stat().st_size / (1024 * 1024):.1f} MiB · '
    f'{pd.Timestamp(DATA_FILE.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M")} '
    '· Local CSV · Pixel-coordinate labels only'
)

metric_columns = st.columns(5)
metric_columns[0].metric('Annotations', f'{total_boxes:,}', icon=':material/target:')
metric_columns[1].metric('Images', f'{total_images:,}', icon=':material/image:')
metric_columns[2].metric('Aircraft classes', f'{class_count:,}', icon=':material/category:')
metric_columns[3].metric('Splits in view', f'{split_count:,}', icon=':material/dataset:')
metric_columns[4].metric(
    'Median box area',
    f'{median_area:.2f}%' if pd.notna(median_area) else 'N/A',
    icon=':material/crop_free:',
    help='Median bounding-box area as a percentage of its full image, using valid boxes.',
)


def answer_aircraft_question(prompt: str) -> str:
    question = re.sub(r'\s+', ' ', prompt.strip().casefold())

    if not question:
        return 'Ask me about annotation counts, aircraft classes, split balance, target size, or data quality.'

    if any(word in question for word in ('summary', 'overview', 'snapshot', 'dataset')):
        median_text = (
            f'{median_area:.2f}% of an image'
            if pd.notna(median_area)
            else 'No valid box area is available.'
        )
        return (
            f'**Current dataset view**\n\n'
            f'- **Annotations:** {total_boxes:,}\n'
            f'- **Images:** {total_images:,}\n'
            f'- **Aircraft classes:** {class_count:,}\n'
            f'- **Splits:** {split_count:,}\n'
            f'- **Invalid boxes:** {invalid_boxes:,}\n'
            f'- **Median valid box area:** {median_text}'
        )

    if 'invalid' in question or 'quality' in question:
        valid_count = total_boxes - invalid_boxes
        invalid_rate = (invalid_boxes / total_boxes * 100) if total_boxes else 0
        return (
            f'The filtered view has **{valid_count:,} valid** and **{invalid_boxes:,} invalid** boxes '
            f'(**{invalid_rate:.2f}% invalid**).'
        )

    if 'largest' in question or 'biggest' in question or 'largest box' in question:
        if valid_boxes.empty:
            return 'There are no valid bounding boxes in the current view.'
        largest = (
            valid_boxes.groupby('class', observed=True)['bbox_area_pct']
            .median()
            .sort_values(ascending=False)
        )
        name = str(largest.index[0])
        return (
            f'**{name}** has the largest median valid bounding box in this view '
            f'({largest.iloc[0]:.2f}% of the image area).'
        )

    if 'rarest' in question or 'fewest' in question or 'least' in question:
        rarest_table = class_summary.reset_index().sort_values(
            ['Annotations', 'class'], ascending=[True, True]
        ).iloc[0]
        return (
            f'**{rarest_table["class"]}** is the rarest or least frequent class here, '
            f'with **{int(rarest_table["Annotations"]):,} annotations**.'
        )

    if 'top class' in question or 'most' in question or 'leader' in question or 'highest' in question:
        leader = class_summary.iloc[0]
        return (
            f'**{leader.name}** has the most annotations in this view: '
            f'**{int(leader["Annotations"]):,} annotations across '
            f'{int(leader["Images"]):,} images**.'
        )

    if 'dense' in question or 'annotation per image' in question or 'busiest' in question:
        densest = split_summary.sort_values(
            ['Annotations per image', 'split'], ascending=[False, True]
        ).iloc[0]
        return (
            f'**{densest["split"]}** is densest, with '
            f'**{densest["Annotations per image"]:.2f} annotations per image**.'
        )

    if 'split' in question:
        lines = [
            f'- **{row["split"]}:** {int(row["Annotations"]):,} annotations, '
            f'{int(row["Images"]):,} images'
            for _, row in split_summary.sort_values('Annotations', ascending=False).iterrows()
        ]
        return 'The split counts are:\n\n' + '\n'.join(lines)

    if 'size' in question or 'scale' in question or 'small' in question or 'medium' in question:
        if valid_boxes.empty:
            return 'There are no valid boxes available for target-size analysis.'
        scale_counts = valid_boxes['target_scale'].value_counts(sort=False)
        lines = [
            f'- **{scale}:** {int(count):,} annotations'
            for scale, count in scale_counts.items()
        ]
        return 'Bounding-box scale mix:\n\n' + '\n'.join(lines)

    if 'class' in question or 'classes' in question:
        top = class_summary.head(10)
        lines = [
            f'- **{name}:** {int(row["Annotations"]):,} annotations'
            for name, row in top.iterrows()
        ]
        return 'Top aircraft classes in this view:\n\n' + '\n'.join(lines)

    if 'filter' in question or 'selected' in question:
        split_text = ', '.join(selected_splits) if selected_splits else 'none'
        class_text = ', '.join(selected_classes) if selected_classes else 'all classes'
        search_text = class_search.strip() or 'none'
        return (
            f'Active filters:\n\n'
            f'- **Splits:** {split_text}\n'
            f'- **Classes:** {class_text}\n'
            f'- **Search:** {search_text}'
        )

    return (
        'I can answer from the current filtered data. Try asking for a **dataset summary**, '
        'the **top aircraft class**, **split counts**, **largest targets**, '
        '**bounding-box scales**, or **data quality**.'
    )


def build_assistant_context() -> str:
    top_classes = [
        {'class': str(name), 'annotations': int(row['Annotations']), 'images': int(row['Images'])}
        for name, row in class_summary.head(10).iterrows()
    ]
    splits = [
        {
            'split': str(row['split']),
            'annotations': int(row['Annotations']),
            'images': int(row['Images']),
            'annotations_per_image': round(float(row['Annotations per image']), 3),
        }
        for _, row in split_summary.iterrows()
    ]
    scale_mix = {}
    if not valid_boxes.empty:
        scale_mix = {
            str(name): int(count)
            for name, count in valid_boxes['target_scale'].value_counts(sort=False).items()
        }
    return json.dumps(
        {
            'annotations': total_boxes,
            'images': total_images,
            'aircraft_classes': class_count,
            'invalid_boxes': invalid_boxes,
            'median_box_area_percent': (
                round(float(median_area), 3) if pd.notna(median_area) else None
            ),
            'top_classes': top_classes,
            'splits': splits,
            'bounding_box_scale_counts': scale_mix,
            'active_filters': {
                'splits': list(selected_splits),
                'classes': list(selected_classes) if selected_classes else 'all',
                'class_search': class_search.strip() or None,
            },
        },
        ensure_ascii=True,
    )


def openai_assistant_answer(conversation: list[dict[str, str]]) -> tuple[str | None, str | None]:
    api_key = os.environ.get('OPENAI_API_KEY')
    try:
        api_key = api_key or st.secrets.get('OPENAI_API_KEY')
        model = os.environ.get('OPENAI_MODEL') or st.secrets.get(
            'OPENAI_MODEL', 'gpt-4o-mini'
        )
    except FileNotFoundError:
        model = os.environ.get('OPENAI_MODEL', 'gpt-4o-mini')

    if not api_key:
        return None, 'OpenAI mode is selected, but no API key is configured. Add `OPENAI_API_KEY` to Streamlit secrets.'

    try:
        openai = import_module('openai')
    except ImportError:
        return None, 'The OpenAI package is not installed. Install the project requirements and restart the app.'

    try:
        client = openai.OpenAI(api_key=api_key, timeout=30, max_retries=1)
        messages = [
            {
                'role': 'system',
                'content': (
                    'You are Aero Intel, a concise aircraft-label dataset analyst. '
                    'Answer only from the provided JSON context; do not invent facts or '
                    'claim the dataset contains image pixels or model predictions. '
                    'If the context does not contain an answer, say so. '
                    f'Current filtered dataset context: {build_assistant_context()}'
                ),
            },
        ]
        messages.extend(conversation[-8:])
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
        )
    except openai.APIError as error:
        return None, f'OpenAI request failed ({type(error).__name__}). Check your API key, quota, and network, then retry.'

    answer = completion.choices[0].message.content
    if not answer or not answer.strip():
        return None, 'OpenAI returned an empty answer. Please try again.'
    return answer.strip(), None


active_view = st.segmented_control(
    'Dashboard section',
    options=['Overview', 'Class explorer', 'Image lab', 'AI Assistant', 'Missions', 'Data quality'],
    selection_mode='single',
    label_visibility='collapsed',
    key='aero_navigation_v2',
)


if active_view == 'Overview':
    st.subheader('Flightline overview', icon=':material/monitoring:')
    overview_left, overview_right = st.columns([1.2, 1])
    with overview_left:
        fig_class = px.bar(
            top_classes.sort_values('Annotations'),
            x='Annotations',
            y='class',
            orientation='h',
            color='Annotations',
            color_continuous_scale=[palette['cyan'], palette['violet'], palette['pink']],
            title=f'Top {len(top_classes)} aircraft classes by annotation count',
            labels={'class': 'Aircraft class'},
            hover_data={'Images': True, 'Annotations': ':,'},
        )
        fig_class.update_layout(coloraxis_showscale=False, yaxis_title='')
        st.plotly_chart(
            style_chart(fig_class, theme_name, colors),
            width='stretch',
            theme=None,
            alt='Horizontal ranking of aircraft classes by number of labeled objects.',
        )
    with overview_right:
        fig_split = px.bar(
            split_summary,
            x='split',
            y='Annotations',
            color='split',
            text='Annotations',
            color_discrete_sequence=colors,
            title='Annotations by train / validation / test split',
            hover_data={'Images': True, 'Annotations per image': ':.2f'},
        )
        fig_split.update_traces(texttemplate='%{text:,}', textposition='outside')
        fig_split.update_layout(showlegend=False, xaxis_title='Dataset split')
        st.plotly_chart(
            style_chart(fig_split, theme_name, colors),
            width='stretch',
            theme=None,
            alt='Annotation counts for each selected dataset split.',
        )

    st.subheader('Split readiness', icon=':material/ssid_chart:')
    readiness = split_summary.copy()
    readiness['Share of annotations'] = (
        readiness['Annotations'] / max(int(readiness['Annotations'].sum()), 1) * 100
    )
    readiness['Share of images'] = (
        readiness['Images'] / max(int(readiness['Images'].sum()), 1) * 100
    )
    st.dataframe(
        readiness.rename(columns={'split': 'Split'}),
        width='stretch',
        hide_index=True,
        column_config={
            'Share of annotations': st.column_config.ProgressColumn(
                'Share of annotations', format='%.1f%%', min_value=0, max_value=100
            ),
            'Share of images': st.column_config.ProgressColumn(
                'Share of images', format='%.1f%%', min_value=0, max_value=100
            ),
            'Annotations per image': st.column_config.NumberColumn(
                'Annotations per image', format='%.2f'
            ),
        },
        alt='Image and annotation counts and relative shares for each split.',
    )


if active_view == 'Class explorer':
    st.subheader('Explore class coverage', icon=':material/airplanemode_active:')
    if not valid_boxes.empty:
        class_sizes = (
            valid_boxes.groupby('class', observed=True)
            .agg(
                Annotations=('filename', 'size'),
                Median_box_area_pct=('bbox_area_pct', 'median'),
                Median_aspect_ratio=('bbox_aspect_ratio', 'median'),
            )
            .sort_values('Annotations', ascending=False)
            .head(top_n)
            .reset_index()
        )
        fig_size = px.scatter(
            class_sizes,
            x='Annotations',
            y='Median_box_area_pct',
            size='Annotations',
            color='class',
            hover_name='class',
            hover_data={'Median_aspect_ratio': ':.2f'},
            color_discrete_sequence=colors,
            title='Class coverage vs. typical labeled object size',
            labels={
                'Annotations': 'Annotations',
                'Median_box_area_pct': 'Median box area (% of image)',
            },
        )
        st.plotly_chart(
            style_chart(fig_size, theme_name, colors),
            width='stretch',
            theme=None,
            alt='Scatter plot comparing class annotation counts with median box area.',
        )

        matrix_classes = class_summary.head(min(top_n, 20)).index.tolist()
        matrix = (
            df[df['class'].isin(matrix_classes)]
            .pivot_table(
                index='class',
                columns='split',
                values='filename',
                aggfunc='size',
                fill_value=0,
            )
        )
        if not matrix.empty:
            fig_matrix = px.imshow(
                matrix,
                aspect='auto',
                color_continuous_scale=[palette['cyan'], palette['violet'], palette['pink']],
                title='Top-class coverage across dataset splits',
                labels={'x': 'Split', 'y': 'Aircraft class', 'color': 'Annotations'},
            )
            st.plotly_chart(
                style_chart(fig_matrix, theme_name, colors),
                width='stretch',
                theme=None,
                alt='Heatmap of annotations for leading aircraft classes across splits.',
            )

        size_counts = (
            valid_boxes['target_scale'].value_counts(sort=False)
            .rename_axis('Target scale')
            .reset_index(name='Annotations')
        )
        fig_scales = px.pie(
            size_counts,
            names='Target scale',
            values='Annotations',
            hole=0.56,
            color_discrete_sequence=colors,
            title='Bounding-box scale mix',
        )
        fig_scales.update_traces(textposition='inside', textinfo='label+percent')
        st.plotly_chart(
            style_chart(fig_scales, theme_name, colors),
            width='stretch',
            theme=None,
            alt='Share of valid annotations with small, medium, and large bounding boxes.',
        )
    else:
        st.info('No valid bounding boxes are available for geometry analysis in this selection.')


if active_view == 'Image lab':
    st.subheader('Image lab', icon=':material/image_search:')
    st.caption(
        'Use a matching image from the local images folder or upload it to compare labels '
        'and optional model predictions.'
    )
    st.caption(f'Local image folder: `{IMAGE_DIR}`')
    image_counts = df.groupby('filename', observed=True).size().sort_values(ascending=False)
    image_controls, image_summary = st.columns([1.15, 1])
    with image_controls:
        image_search = st.text_input(
            'Find an image ID',
            placeholder='Paste a filename or part of its ID',
            key='aero_image_search',
        )
        uploaded_image = st.file_uploader(
            'Optional: upload the matching image',
            type=['jpg', 'jpeg', 'png', 'webp'],
            help='Image files are not included in the labels CSV. The uploaded filename should match the CSV image ID.',
            key='aero_image_upload',
        )
    uploaded_id = Path(uploaded_image.name).stem if uploaded_image else ''
    if image_search.strip():
        matching_counts = image_counts[
            image_counts.index.to_series().str.contains(
                image_search.strip(), case=False, regex=False, na=False
            ).to_numpy()
        ].head(150)
    else:
        matching_counts = image_counts.head(150)
    image_options = matching_counts.index.astype(str).tolist()
    if uploaded_id and uploaded_id in image_counts.index and uploaded_id not in image_options:
        image_options.insert(0, uploaded_id)

    if not image_options:
        st.info('No image IDs match that search. Try another part of the filename.')
    else:
        selected_image = st.selectbox(
            'Select a labeled image',
            options=image_options,
            format_func=lambda image_id: f'{image_id} · {int(image_counts.loc[image_id]):,} boxes',
            key='aero_image_id',
        )
        image_rows = df.loc[df['filename'].eq(selected_image)].copy()
        valid_image_rows = image_rows.loc[image_rows['bbox_valid']]
        image_width = int(image_rows['width'].iloc[0])
        image_height = int(image_rows['height'].iloc[0])
        uploaded_matches = bool(uploaded_image and uploaded_id == selected_image)
        local_image_path = find_local_image(selected_image)
        if uploaded_matches:
            image_bytes = uploaded_image.getvalue()
            image_mime = uploaded_image.type
        elif local_image_path:
            image_bytes = local_image_path.read_bytes()
            image_mime = mimetypes.guess_type(local_image_path.name)[0] or 'image/jpeg'
        else:
            image_bytes = None
            image_mime = ''
        with image_summary:
            st.markdown('#### Image snapshot')
            image_metrics = st.columns(2)
            image_metrics[0].metric('Objects', f'{len(image_rows):,}')
            image_metrics[1].metric('Classes', f'{image_rows["class"].nunique():,}')
            st.caption(f'Canvas size: {image_width:,} × {image_height:,} px')
            class_mix = image_rows['class'].value_counts()
            st.caption(
                ' · '.join(f'{name}: {count}' for name, count in class_mix.head(5).items())
            )

        draw_limit = min(max(len(valid_image_rows), 1), 250)
        boxes_to_draw = st.slider(
            'Boxes to draw',
            min_value=1,
            max_value=draw_limit,
            value=min(draw_limit, 30),
            key='aero_boxes_to_draw',
            help='Limit the overlay to keep dense images responsive.',
        )
        preview_rows = valid_image_rows.head(boxes_to_draw)
        detector_available = MODEL_PATH.is_file()
        if detector_available:
            run_detector = st.toggle(
                'Run aircraft model predictions',
                key='aero_run_detector',
                help='Requires a compatible trained Ultralytics model at the configured path.',
            )
        else:
            run_detector = False
            st.info(
                f'Automatic detection is ready when a trained model is available at `{MODEL_PATH}`. '
                'This project does not include trained weights.'
            )

        predictions = []
        if run_detector:
            if image_bytes is None:
                st.warning('Choose or upload the matching image before running the detector.')
            else:
                try:
                    detector = load_aircraft_detector(
                        str(MODEL_PATH.resolve()), MODEL_PATH.stat().st_mtime_ns
                    )
                    image_module = import_module('PIL.Image')
                    image_pixels = image_module.open(BytesIO(image_bytes)).convert('RGB')
                    prediction = detector.predict(source=image_pixels, verbose=False)[0]
                    if prediction.boxes is not None:
                        names = prediction.names
                        for coordinates, confidence, class_index in zip(
                            prediction.boxes.xyxy.cpu().tolist(),
                            prediction.boxes.conf.cpu().tolist(),
                            prediction.boxes.cls.cpu().tolist(),
                        ):
                            label = (
                                names.get(int(class_index), str(int(class_index)))
                                if isinstance(names, dict)
                                else names[int(class_index)]
                            )
                            predictions.append((coordinates, float(confidence), str(label)))
                except ImportError:
                    st.error(
                        'The optional detector package is missing. Install `requirements-detection.txt` '
                        'and restart the app.'
                    )
                except (OSError, RuntimeError, ValueError) as error:
                    st.error(f'Could not run the aircraft detector: {error}')

        figure = go.Figure()
        show_matching_image = image_bytes is not None
        if show_matching_image:
            encoded_image = base64.b64encode(image_bytes).decode('ascii')
            figure.add_layout_image(
                source=f'data:{image_mime};base64,{encoded_image}',
                xref='x',
                yref='y',
                x=0,
                y=0,
                sizex=image_width,
                sizey=image_height,
                sizing='stretch',
                layer='below',
            )
        else:
            figure.add_shape(
                type='rect',
                x0=0,
                y0=0,
                x1=image_width,
                y1=image_height,
                line={'color': '#334155', 'width': 1},
                fillcolor='#111827',
                layer='below',
            )
        class_colors = {
            class_name: colors[index % len(colors)]
            for index, class_name in enumerate(sorted(available_classes))
        }
        for _, row in preview_rows.iterrows():
            class_name = str(row['class'])
            color = class_colors[class_name]
            figure.add_shape(
                type='rect',
                x0=row['xmin'],
                y0=row['ymin'],
                x1=row['xmax'],
                y1=row['ymax'],
                line={'color': color, 'width': 3},
                fillcolor=f'{color}22',
            )
            figure.add_annotation(
                x=row.xmin,
                y=row.ymin,
                text=class_name,
                showarrow=False,
                xanchor='left',
                yanchor='bottom',
                font={'color': '#FFFFFF', 'size': 11},
                bgcolor=f'{color}CC',
                borderpad=3,
            )
        for coordinates, confidence, class_name in predictions:
            x0, y0, x1, y1 = coordinates
            figure.add_shape(
                type='rect',
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                line={'color': '#FFC857', 'width': 2, 'dash': 'dash'},
                fillcolor='rgba(255, 200, 87, 0.08)',
            )
            figure.add_annotation(
                x=x0,
                y=y0,
                text=f'{class_name} · {confidence:.0%}',
                showarrow=False,
                xanchor='left',
                yanchor='top',
                font={'color': '#111827', 'size': 10},
                bgcolor='#FFC857',
                borderpad=3,
            )
        figure.update_xaxes(range=[0, image_width], visible=False, constrain='domain')
        figure.update_yaxes(
            range=[image_height, 0],
            visible=False,
            scaleanchor='x',
            scaleratio=1,
        )
        figure.update_layout(
            height=max(380, min(780, int(680 * image_height / image_width))),
            margin={'l': 8, 'r': 8, 't': 8, 'b': 8},
            paper_bgcolor=THEMES[theme_name]['paper_bgcolor'],
            plot_bgcolor='#111827',
            showlegend=False,
            dragmode='pan',
        )
        st.plotly_chart(
            figure,
            width='stretch',
            theme=None,
            config={'scrollZoom': True, 'displaylogo': False},
            alt='Interactive image or image-coordinate canvas with labeled bounding boxes.',
            key='aero_image_preview',
        )
        if uploaded_image and not uploaded_matches and local_image_path is None:
            st.warning(
                f'Uploaded image ID `{uploaded_id}` does not match selected ID `{selected_image}`. '
                'Choose its matching ID to overlay the boxes.'
            )
        elif not show_matching_image:
            st.info(
                'The CSV contains labels but no matching image was found. Put it in the local '
                'images folder or upload it above to see boxes on the aircraft photo.'
            )

        st.markdown('#### Bounding boxes')
        st.caption(
            f'Showing {len(preview_rows):,} of {len(valid_image_rows):,} valid boxes. '
            'Select a row to inspect its exact coordinates.'
        )
        box_table = st.dataframe(
            preview_rows[
                ['class', 'xmin', 'ymin', 'xmax', 'ymax', 'bbox_area_pct', 'bbox_aspect_ratio']
            ].reset_index(drop=True),
            width='stretch',
            hide_index=True,
            on_select='rerun',
            selection_mode='single-row',
            key='aero_image_box_table',
            column_config={
                'bbox_area_pct': st.column_config.NumberColumn(
                    'Box area (% image)', format='%.3f%%'
                ),
                'bbox_aspect_ratio': st.column_config.NumberColumn(
                    'Aspect ratio', format='%.2f'
                ),
            },
            alt='Bounding-box coordinates for the selected image.',
        )
        if box_table.selection.rows and box_table.selection.rows[0] < len(preview_rows):
            selected_box = preview_rows.iloc[box_table.selection.rows[0]]
            st.success(
                f'{selected_box["class"]}: x {selected_box["xmin"]:.0f}–'
                f'{selected_box["xmax"]:.0f}, y {selected_box["ymin"]:.0f}–'
                f'{selected_box["ymax"]:.0f}'
            )


if active_view == 'AI Assistant':
    st.subheader('Aero AI assistant', icon=':material/smart_toy:')
    st.caption(
        'Ask questions about the currently filtered dataset. '
        'Use the local assistant without a key, or enable OpenAI for natural-language answers.'
    )

    try:
        has_openai_key = bool(
            os.environ.get('OPENAI_API_KEY') or st.secrets.get('OPENAI_API_KEY')
        )
    except FileNotFoundError:
        has_openai_key = bool(os.environ.get('OPENAI_API_KEY'))
    assistant_mode = st.segmented_control(
        'Assistant mode',
        options=['Local', 'Auto', 'OpenAI'],
        default='Auto' if has_openai_key else 'Local',
        key='aero_assistant_mode',
        help='Auto uses OpenAI when configured and otherwise answers locally.',
    )
    if assistant_mode == 'OpenAI' and not has_openai_key:
        st.info('Add `OPENAI_API_KEY` to `.streamlit/secrets.toml` to enable OpenAI answers.')
    elif assistant_mode in ('Auto', 'OpenAI') and has_openai_key:
        st.caption('OpenAI receives your question and summarized filtered CSV statistics, not image files.')

    assistant_filter_signature = (
        tuple(selected_splits),
        tuple(selected_classes),
        class_search.strip().casefold(),
    )
    if st.session_state.get('aero_assistant_filter_signature') != assistant_filter_signature:
        st.session_state['aero_assistant_messages'] = []
        st.session_state['aero_assistant_filter_signature'] = assistant_filter_signature
    st.session_state.setdefault('aero_assistant_messages', [])

    header_left, header_right = st.columns([4, 1])
    with header_right:
        st.button(
            'Clear chat',
            icon=':material/delete_sweep:',
            key='aero_clear_assistant',
            on_click=lambda: st.session_state.update(aero_assistant_messages=[]),
            width='stretch',
        )

    for message in st.session_state['aero_assistant_messages']:
        with st.chat_message(
            message['role'],
            avatar=':material/person:' if message['role'] == 'user' else ':material/robot:',
        ):
            st.markdown(message['content'])

    prompt = st.chat_input(
        'Ask about this aircraft dataset',
        submit_mode='disable',
        key='aero_assistant_input',
    )

    if not st.session_state['aero_assistant_messages']:
        suggestions = st.empty()
        suggestion_options = [
            'Give me a dataset summary',
            'Which aircraft class has the most annotations?',
            'Which split has the highest density?',
            'Which boxes have data-quality issues?',
        ]
        selected_suggestion = suggestions.pills(
            'Try asking',
            suggestion_options,
            label_visibility='collapsed',
            key='aero_assistant_suggestions',
        )
        if selected_suggestion and prompt is None:
            prompt = selected_suggestion
        if prompt:
            suggestions.empty()

    if prompt:
        st.session_state['aero_assistant_messages'].append({
            'role': 'user',
            'content': prompt,
        })
        with st.chat_message('user', avatar=':material/person:'):
            st.markdown(prompt)

        with st.chat_message('assistant', avatar=':material/robot:'):
            with st.status('Analyzing filtered labels', type='compact') as status:
                with st.status('Checking aircraft classes', type='step'):
                    if assistant_mode == 'Local':
                        response = answer_aircraft_question(prompt)
                    else:
                        conversation = [
                            {'role': message['role'], 'content': message['content']}
                            for message in st.session_state['aero_assistant_messages'][-8:]
                            if message['role'] in ('user', 'assistant')
                        ]
                        response, assistant_error = openai_assistant_answer(
                            conversation
                        )
                        if assistant_error:
                            if assistant_mode == 'Auto':
                                st.warning(
                                    f'{assistant_error} Using the local assistant for this answer.'
                                )
                                response = answer_aircraft_question(prompt)
                            else:
                                st.error(assistant_error)
                                response = 'OpenAI did not provide an answer. Switch to Local mode or configure OpenAI, then try again.'
                status.update(label='Analysis complete', state='complete')
            st.markdown(response)

        st.session_state['aero_assistant_messages'].append({
            'role': 'assistant',
            'content': response,
        })


if active_view == 'Missions':
    st.subheader('Mission board', icon=':material/flag:')
    st.caption(
        'Complete data-analysis challenges using only the currently filtered annotations. '
        'Change a filter any time to generate a fresh mission briefing.'
    )

    missions = []
    if not class_summary.empty:
        class_options = sorted(class_summary.index.tolist())
        missions.append({
            'id': 'class_leader',
            'title': '01 · Flightline census',
            'question': 'Which aircraft class has the most annotations in this view?',
            'options': class_options,
            'answer': str(class_summary.index[0]),
            'hint': 'Compare the class ranking in the Flightline overview.',
        })
    if len(split_summary) > 1:
        busiest_split = split_summary.sort_values(
            ['Annotations', 'split'], ascending=[False, True]
        ).iloc[0]['split']
        missions.append({
            'id': 'split_leader',
            'title': '02 · Split reconnaissance',
            'question': 'Which split contains the most annotations?',
            'options': sorted(split_summary['split'].astype(str).unique()),
            'answer': str(busiest_split),
            'hint': 'Read the split bar chart or split-readiness table.',
        })
        densest_split = split_summary.sort_values(
            ['Annotations per image', 'split'], ascending=[False, True]
        ).iloc[0]['split']
        missions.append({
            'id': 'image_density',
            'title': '03 · Image density scan',
            'question': 'Which split has the highest average number of annotations per image?',
            'options': sorted(split_summary['split'].astype(str).unique()),
            'answer': str(densest_split),
            'hint': 'Compare “Annotations per image” in the split-readiness table.',
        })
    if not valid_boxes.empty:
        largest_class = (
            valid_boxes.groupby('class', observed=True)['bbox_area_pct']
            .median()
            .sort_values(ascending=False)
        )
        if len(largest_class) > 1:
            missions.append({
                'id': 'largest_targets',
                'title': '04 · Wide-angle sweep',
                'question': 'Which class has the largest median bounding-box area?',
                'options': sorted(largest_class.index.tolist()),
                'answer': str(largest_class.index[0]),
                'hint': 'Use the class coverage vs. object-size scatter plot.',
            })
        scale_counts = valid_boxes['target_scale'].value_counts()
        missions.append({
            'id': 'scale_mix',
            'title': '05 · Scale calibration',
            'question': 'Which bounding-box size tier appears most often?',
            'options': sorted(scale_counts.index.astype(str).tolist()),
            'answer': str(scale_counts.index[0]),
            'hint': 'Review the bounding-box scale mix chart.',
        })
        smallest_class = (
            valid_boxes.groupby('class', observed=True)['bbox_aspect_ratio']
            .median()
            .dropna()
            .sort_values()
        )
        if len(smallest_class) > 1:
            missions.append({
                'id': 'narrowest_targets',
                'title': '06 · Narrowband identification',
                'question': 'Which class has the narrowest median bounding-box aspect ratio?',
                'options': sorted(smallest_class.index.tolist()),
                'answer': str(smallest_class.index[0]),
                'hint': 'Compare median width-to-height ratios in the class coverage view.',
            })
    if len(class_summary) > 1:
        rarest_class = str(class_summary.index[-1])
        missions.append({
            'id': 'rarest_class',
            'title': '07 · Rare signal',
            'question': 'Which aircraft class has the fewest annotations in this view?',
            'options': sorted(class_summary.index.astype(str).tolist()),
            'answer': rarest_class,
            'hint': 'Check the lowest-ranked class in the flightline census.',
        })
    invalid_count = int((~df['bbox_valid']).sum())
    invalid_options = sorted(set([0, invalid_count]))
    if invalid_count > 0:
        missions.append({
            'id': 'invalid_count',
            'title': '08 · Quality control',
            'question': 'How many invalid bounding boxes are in this filtered view?',
            'options': [str(value) for value in invalid_options],
            'answer': str(invalid_count),
            'hint': 'Open the Data quality section and check the invalid-box metric.',
        })

    mission_difficulties = {
        'class_leader': ('Easy', 10),
        'split_leader': ('Easy', 10),
        'image_density': ('Medium', 20),
        'largest_targets': ('Medium', 20),
        'scale_mix': ('Easy', 10),
        'narrowest_targets': ('Hard', 30),
        'rarest_class': ('Medium', 20),
        'invalid_count': ('Easy', 10),
    }
    for item in missions:
        item['difficulty'], item['points'] = mission_difficulties[item['id']]

    filter_signature = (
        tuple(selected_splits),
        tuple(selected_classes),
        class_search.strip().casefold(),
    )
    previous_signature = st.session_state.get('aero_mission_filter_signature')
    if previous_signature is not None and previous_signature != filter_signature:
        st.session_state['aero_completed_missions'] = []
        st.session_state['aero_mission_points'] = 0
    st.session_state['aero_mission_filter_signature'] = filter_signature
    st.session_state.setdefault('aero_completed_missions', [])
    st.session_state.setdefault('aero_mission_points', 0)
    completed = set(st.session_state['aero_completed_missions'])

    mission_header = st.columns([1, 1, 1, 1.4])
    progress_slot = st.empty()
    with mission_header[3]:
        if st.button('Reset mission progress', icon=':material/restart_alt:', key='reset_aero_missions'):
            st.session_state['aero_completed_missions'] = []
            st.session_state['aero_mission_points'] = 0
            st.rerun()

    if missions:
        mission_titles = {mission['title']: mission for mission in missions}
        selected_title = st.selectbox(
            'Choose a mission',
            options=list(mission_titles),
            key='aero_selected_mission',
        )
        mission = mission_titles[selected_title]
        st.markdown(f'### {mission["title"]}')
        st.badge(
            f'{mission["difficulty"]} · {mission["points"]} points',
            color={
                'Easy': 'green',
                'Medium': 'orange',
                'Hard': 'red',
            }[mission['difficulty']],
        )
        st.write(mission['question'])
        with st.form(f'aero_mission_form_{mission["id"]}'):
            guess = st.selectbox(
                'Your answer',
                options=mission['options'],
                key=f'aero_mission_answer_{mission["id"]}',
            )
            submitted = st.form_submit_button(
                'Submit mission answer',
                icon=':material/rocket_launch:',
                width='stretch',
            )
        if submitted:
            if guess == mission['answer']:
                if mission['id'] in completed:
                    st.success('Mission already cleared — points are awarded only once.')
                else:
                    st.session_state['aero_mission_points'] += mission['points']
                    completed.add(mission['id'])
                    st.session_state['aero_completed_missions'] = sorted(completed)
                    st.success(
                        f'Mission complete — your read of the label data is correct. '
                        f'+{mission["points"]} points.'
                    )
            else:
                st.error('Not quite. Recheck the relevant chart, then try again.')
            st.info(f'Briefing hint: {mission["hint"]}')

        progress_payload = {
            'version': 1,
            'filters': {
                'splits': list(selected_splits),
                'classes': list(selected_classes),
                'search': class_search.strip().casefold(),
            },
            'completed_missions': sorted(completed),
        }
        progress_columns = st.columns(2)
        progress_columns[0].download_button(
            'Save mission progress',
            data=json.dumps(progress_payload, indent=2),
            file_name='aero_mission_progress.json',
            mime='application/json',
            icon=':material/download:',
            width='stretch',
        )
        progress_file = progress_columns[1].file_uploader(
            'Restore saved progress',
            type=['json'],
            key='aero_mission_progress_upload',
            help='Progress can only be restored for the same filters and available missions.',
        )
        if progress_file is not None:
            progress_data = progress_file.getvalue()
            progress_digest = hashlib.sha256(progress_data).hexdigest()
            if st.session_state.get('aero_progress_import_digest') != progress_digest:
                try:
                    imported = json.loads(progress_data.decode('utf-8'))
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    st.error(f'Could not read mission progress JSON: {error}')
                    st.session_state['aero_progress_import_digest'] = progress_digest
                else:
                    current_ids = {item['id'] for item in missions}
                    imported_ids = imported.get('completed_missions') if isinstance(imported, dict) else None
                    expected_filters = progress_payload['filters']
                    if (
                        not isinstance(imported, dict)
                        or imported.get('version') != 1
                        or imported.get('filters') != expected_filters
                        or not isinstance(imported_ids, list)
                        or any(not isinstance(item, str) for item in imported_ids)
                        or not set(imported_ids).issubset(current_ids)
                    ):
                        st.error(
                            'Progress file is invalid or belongs to different filters/missions. '
                            'Choose a progress file saved from this view.'
                        )
                    else:
                        completed = set(imported_ids)
                        st.session_state['aero_completed_missions'] = sorted(completed)
                        st.session_state['aero_mission_points'] = sum(
                            item['points'] for item in missions if item['id'] in completed
                        )
                        st.success('Mission progress restored.')
                    st.session_state['aero_progress_import_digest'] = progress_digest
        completed_count = len(completed & {item['id'] for item in missions})
        mission_header[0].metric('Missions cleared', f'{completed_count} / {len(missions)}')
        mission_header[1].metric(
            'Mission points', f'{st.session_state["aero_mission_points"]:,}'
        )
        achievements = []
        if completed_count >= 3:
            achievements.append('Recon scout')
        if completed_count >= 5:
            achievements.append('Flightline analyst')
        if completed_count == len(missions):
            achievements.append('Aero Intel ace')
        mission_header[2].markdown(
            '**Achievements**\n\n' + (' · '.join(achievements) if achievements else 'None yet')
        )
        progress_slot.progress(
            completed_count / max(len(missions), 1),
            text=f'{completed_count} / {len(missions)} missions completed',
        )
        st.divider()
        mission_cards = st.columns(min(len(missions), 3))
        for index, item in enumerate(missions):
            with mission_cards[index % len(mission_cards)]:
                status = '✅ Complete' if item['id'] in completed else '◉ Ready'
                st.markdown(f'**{status} · {item["title"]}**')
                st.caption(item['question'])
    else:
        st.info('Select more than one class or split to unlock comparison missions.')


if active_view == 'Data quality':
    st.subheader('Label quality & export', icon=':material/fact_check:')
    st.caption(
        'Bounding-box validity checks that coordinates are numeric, have positive area, '
        'and stay within their image dimensions.'
    )
    quality_metrics = st.columns(4)
    quality_metrics[0].metric('Valid boxes', f'{total_boxes - invalid_boxes:,}')
    quality_metrics[1].metric('Invalid boxes', f'{invalid_boxes:,}')
    quality_metrics[2].metric(
        'Invalid rate',
        f'{invalid_boxes / total_boxes * 100:.2f}%' if total_boxes else 'N/A',
    )
    quality_metrics[3].metric(
        'Images with labels',
        f'{total_images:,}',
        help='Unique filenames represented by the filtered annotation rows.',
    )

    if invalid_boxes:
        st.warning('Invalid bounding boxes are included in the exported rows and excluded from geometry charts.')
        st.dataframe(
            df.loc[~df['bbox_valid'], [
                'filename', 'width', 'height', 'class', 'xmin', 'ymin', 'xmax', 'ymax', 'split'
            ]].head(100),
            width='stretch',
            hide_index=True,
            alt='Sample of invalid bounding-box rows in the selected annotations.',
        )
    else:
        st.success('All selected rows have valid class, split, image dimensions, and in-bounds box coordinates.')

    st.markdown('#### Filtered annotation sample')
    st.dataframe(
        df[
            ['filename', 'width', 'height', 'class', 'xmin', 'ymin', 'xmax', 'ymax', 'split', 'bbox_valid']
        ].head(100),
        width='stretch',
        hide_index=True,
        alt='First 100 rows from the currently filtered aircraft annotations.',
    )
    st.download_button(
        'Download filtered annotations',
        data=df.drop(
            columns=[
                'bbox_width', 'bbox_height', 'bbox_area_pct',
                'bbox_aspect_ratio', 'target_scale',
            ],
            errors='ignore',
        ).to_csv(index=False).encode('utf-8'),
        file_name='aircraft_labels_filtered.csv',
        mime='text/csv',
        icon=':material/download:',
        width='stretch',
    )

st.caption(
    'Aero Intel · local CSV analytics · no external AI service, image classifier, or live surveillance feed.'
)

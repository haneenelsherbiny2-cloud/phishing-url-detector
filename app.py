import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
import socket
import re
import ipaddress
from urllib.parse import urlparse, urljoin
from bs4 import BeautifulSoup
import tldextract

# PAGE CONFIG
st.set_page_config(
    page_title="Phishing Website Detector",
    page_icon="🛡️",
    layout="wide"
)

# DARK UI


st.markdown("""
<style>

.stApp {
    background-color: #050505;
    color: #ffffff;
}

[data-testid="stHeader"] {
    background-color: #050505;
}

[data-testid="stSidebar"] {
    background-color: #0b0b0b;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
}

/* Main title */

.main-title {
    text-align: center;
    font-size: 45px;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #a1a1aa;
    font-size: 18px;
    margin-bottom: 35px;
}

/* Cards */

.card {
    background-color: #111111;
    border: 1px solid #262626;
    border-radius: 16px;
    padding: 25px;
    margin-top: 20px;
}

/* Result */

.safe {
    background-color: #071a0d;
    border: 1px solid #166534;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
}

.phishing {
    background-color: #1a0707;
    border: 1px solid #991b1b;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
}

.result-title {
    font-size: 32px;
    font-weight: 800;
}

.result-text {
    color: #d4d4d8;
    font-size: 17px;
    margin-top: 10px;
}

/* Input */

.stTextInput input {
    background-color: #111111 !important;
    color: white !important;
    border: 1px solid #333333 !important;
    border-radius: 10px !important;
}

/* Button */

.stButton > button {
    width: 100%;
    height: 55px;
    background-color: #ffffff;
    color: #000000;
    font-size: 18px;
    font-weight: 800;
    border-radius: 10px;
    border: none;
}

.stButton > button:hover {
    background-color: #d4d4d4;
}

/* Metrics */

[data-testid="stMetric"] {
    background-color: #111111;
    border: 1px solid #262626;
    padding: 15px;
    border-radius: 12px;
}

/* Expander */

.streamlit-expanderHeader {
    background-color: #111111;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# LOAD MODEL


@st.cache_resource
def load_resources():

    model = joblib.load(
        "phishing_detection_model.pkl"
    )

    feature_names = joblib.load(
        "feature_names.pkl"
    )

    return model, feature_names


try:

    model, feature_names = load_resources()

except Exception as e:

    st.error("Could not load the model files.")
    st.exception(e)
    st.stop()

# EXPECTED FEATURES


EXPECTED_FEATURES = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "SSLfinal_State",
    "Domain_registeration_length",
    "Favicon",
    "port",
    "HTTPS_token",
    "Request_URL",
    "URL_of_Anchor",
    "Links_in_tags",
    "SFH",
    "Submitting_to_email",
    "Abnormal_URL",
    "Redirect",
    "on_mouseover",
    "RightClick",
    "popUpWidnow",
    "Iframe",
    "age_of_domain",
    "DNSRecord",
    "web_traffic",
    "Page_Rank",
    "Google_Index",
    "Links_pointing_to_page",
    "Statistical_report"
]

# HELPER FUNCTIONS


def normalize_url(url):

    url = url.strip()

    if not url:
        raise ValueError("Please enter a URL.")

    if not re.match(
        r"^https?://",
        url,
        re.IGNORECASE
    ):
        url = "https://" + url

    parsed = urlparse(url)

    if not parsed.hostname:
        raise ValueError("Invalid URL.")

    return url


def is_private_or_local(hostname):

    try:

        ip = ipaddress.ip_address(hostname)

        return (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
        )

    except ValueError:

        hostname = hostname.lower()

        blocked = [
            "localhost",
            "localhost.localdomain"
        ]

        return (
            hostname in blocked
            or hostname.endswith(".local")
        )


def get_domain(url):

    extracted = tldextract.extract(url)

    if extracted.domain and extracted.suffix:

        return (
            extracted.domain
            + "."
            + extracted.suffix
        )

    return extracted.domain


def same_domain(url1, url2):

    d1 = get_domain(url1)
    d2 = get_domain(url2)

    return d1 == d2


def phishing_risk_score(url, feature_map):
    """Return a normalized risk value from 0 to 1 based on obvious phishing signals."""
    hostname = urlparse(url).hostname or ""
    host = hostname.lower()

    risk = 0.0

    strong_signals = {
        "Shortining_Service": 0.32,
        "having_IP_Address": 0.20,
        "having_At_Symbol": 0.18,
        "double_slash_redirecting": 0.16,
        "Prefix_Suffix": 0.18,
        "HTTPS_token": 0.20,
        "SSLfinal_State": 0.12,
        "Favicon": 0.10,
        "Request_URL": 0.10,
        "URL_of_Anchor": 0.10,
        "Links_in_tags": 0.08,
        "SFH": 0.10,
        "Submitting_to_email": 0.18,
        "Redirect": 0.10,
        "Iframe": 0.08,
    }

    for feature_name, weight in strong_signals.items():
        if feature_map.get(feature_name) == 1:
            risk += weight

    if any(token in host for token in [
        "login", "verify", "secure", "signin", "update",
        "confirm", "billing", "account", "password", "bank"
    ]):
        risk += 0.18

    if host.count("-") >= 1:
        risk += 0.12

    if host.count(".") >= 3 and not host.startswith("www."):
        risk += 0.08

    if any(domain in host for domain in [
        "bit.ly", "tinyurl.com", "goo.gl", "t.co",
        "ow.ly", "is.gd", "shorturl.at", "cutt.ly"
    ]):
        risk += 0.25

    if url.startswith("http://"):
        risk += 0.08

    return min(risk, 1.0)


def get_prediction_label(prediction):
    """Map model classes to the correct UI label based on the dataset semantics."""
    # Notebook labels: 0 = Legitimate, 1 = Phishing
    return "PHISHING WEBSITE" if prediction == 1 else "LEGITIMATE WEBSITE"


# FEATURE EXTRACTION
def extract_features(url):

    url = normalize_url(url)

    parsed = urlparse(url)

    hostname = parsed.hostname

    if is_private_or_local(hostname):

        raise ValueError(
            "Local or private network URLs are not allowed."
        )

    domain = get_domain(url)

    features = {}

    # 1. having_IP_Address
  

    try:

        ipaddress.ip_address(hostname)

        features["having_IP_Address"] = 1

    except ValueError:

        features["having_IP_Address"] = -1

    # 2. URL_Length
    

    length = len(url)

    if length < 54:

        features["URL_Length"] = -1

    elif length <= 75:

        features["URL_Length"] = 0

    else:

        features["URL_Length"] = 1

    # 3. Shortining_Service
    

    shortening_domains = [
        "bit.ly",
        "tinyurl.com",
        "goo.gl",
        "t.co",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "cutt.ly",
        "shorturl.at",
        "rebrand.ly",
        "tiny.cc"
    ]

    features["Shortining_Service"] = int(
        any(
            hostname.lower() == d
            or hostname.lower().endswith("." + d)
            for d in shortening_domains
        )
    )

    # 4. having_At_Symbol
    
    features["having_At_Symbol"] = int(
        "@" in url
    )

    # 5. double_slash_redirecting
   
    path = parsed.path

    features["double_slash_redirecting"] = int(
        "//" in path
    )

    # 6. Prefix_Suffix
  

    features["Prefix_Suffix"] = (
        1 if "-" in domain else -1
    )

    # 7. having_Sub_Domain
   

    extracted = tldextract.extract(url)

    subdomain = extracted.subdomain

    if not subdomain:

        features["having_Sub_Domain"] = -1

    elif subdomain.count(".") == 0:

        features["having_Sub_Domain"] = 0

    else:

        features["having_Sub_Domain"] = 1

    # Request website
   

    headers = {
        "User-Agent":
        "Mozilla/5.0 "
        "(Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 "
        "(KHTML, like Gecko) "
        "Chrome/120 Safari/537.36"
    }

    response = None

    try:

        response = requests.get(
            url,
            headers=headers,
            timeout=8,
            allow_redirects=True,
            verify=True
        )

        final_url = response.url
        html = response.text

    except Exception:

        final_url = url
        html = ""

    # 8. SSLfinal_State
    

    if parsed.scheme.lower() == "https":

        try:

            requests.get(
                url,
                headers=headers,
                timeout=5,
                verify=True
            )

            features["SSLfinal_State"] = -1

        except Exception:

            features["SSLfinal_State"] = 1

    else:

        features["SSLfinal_State"] = 0

    # 9. Domain_registeration_length
    

    try:

        import whois
        from datetime import datetime

        info = whois.whois(domain)

        expiration = info.expiration_date

        if isinstance(expiration, list):

            expiration = expiration[0]

        if expiration:

            remaining_days = (
                expiration.replace(tzinfo=None)
                - datetime.utcnow()
            ).days

            if remaining_days > 365:

                features[
                    "Domain_registeration_length"
                ] = -1

            else:

                features[
                    "Domain_registeration_length"
                ] = 1

        else:

            features[
                "Domain_registeration_length"
            ] = 0

    except Exception:

        features[
            "Domain_registeration_length"
        ] = 0

    # BeautifulSoup

    soup = BeautifulSoup(
        html,
        "html.parser"
    )

    # 10. Favicon
    favicon_external = False

    for link in soup.find_all("link"):

        rel = link.get("rel", [])

        if any(
            "icon" in str(x).lower()
            for x in rel
        ):

            href = link.get("href")

            if href:

                full = urljoin(
                    final_url,
                    href
                )

                if not same_domain(
                    final_url,
                    full
                ):

                    favicon_external = True

                break

    features["Favicon"] = int(
        favicon_external
    )

    # 11. port

    port = parsed.port

    if port is None:

        features["port"] = 0

    elif port in [80, 443]:

        features["port"] = 0

    else:

        features["port"] = 1

    # 12. HTTPS_token

    features["HTTPS_token"] = int(
        "https" in hostname.lower()
    )

    # 13. Request_URL

    resources = []

    for tag in soup.find_all(
        [
            "img",
            "script",
            "link",
            "video",
            "audio",
            "source"
        ]
    ):

        src = (
            tag.get("src")
            or tag.get("href")
        )

        if src:

            resources.append(
                urljoin(
                    final_url,
                    src
                )
            )

    if resources:

        external = sum(
            1
            for resource in resources
            if not same_domain(
                final_url,
                resource
            )
        )

        percentage = (
            external / len(resources)
        ) * 100

        if percentage < 22:

            features["Request_URL"] = 1

        elif percentage <= 61:

            features["Request_URL"] = 0

        else:

            features["Request_URL"] = -1

    else:

        features["Request_URL"] = 1

    # 14. URL_of_Anchor

    anchors = soup.find_all("a")

    if anchors:

        suspicious = 0

        for a in anchors:

            href = a.get(
                "href",
                ""
            )

            if (
                not href
                or href.startswith("#")
                or href.lower().startswith("javascript")
            ):

                suspicious += 1

            else:

                full = urljoin(
                    final_url,
                    href
                )

                if not same_domain(
                    final_url,
                    full
                ):

                    suspicious += 1

        percentage = (
            suspicious / len(anchors)
        ) * 100

        if percentage < 31:

            features["URL_of_Anchor"] = 1

        elif percentage <= 67:

            features["URL_of_Anchor"] = 0

        else:

            features["URL_of_Anchor"] = -1

    else:

        features["URL_of_Anchor"] = 1


    # 15. Links_in_tags

    tags = soup.find_all(
        [
            "meta",
            "script",
            "link"
        ]
    )

    if tags:

        external = 0

        for tag in tags:

            href = (
                tag.get("href")
                or tag.get("src")
            )

            if href:

                full = urljoin(
                    final_url,
                    href
                )

                if not same_domain(
                    final_url,
                    full
                ):

                    external += 1

        percentage = (
            external / len(tags)
        ) * 100

        if percentage < 17:

            features["Links_in_tags"] = 1

        elif percentage <= 81:

            features["Links_in_tags"] = 0

        else:

            features["Links_in_tags"] = -1

    else:

        features["Links_in_tags"] = 1

    # 16. SFH

    forms = soup.find_all("form")

    sfh_value = 1

    for form in forms:

        action = form.get(
            "action",
            ""
        ).strip()

        if (
            action == ""
            or action.lower() == "about:blank"
        ):

            sfh_value = -1
            break

        full_action = urljoin(
            final_url,
            action
        )

        if not same_domain(
            final_url,
            full_action
        ):

            sfh_value = 0

    features["SFH"] = sfh_value

    # 17. Submitting_to_email

    page_lower = html.lower()

    features["Submitting_to_email"] = int(
        "mailto:" in page_lower
        or "mail(" in page_lower
    )

    # 18. Abnormal_URL

    features["Abnormal_URL"] = int(
        hostname.lower() not in url.lower()
    )

    # 19. Redirect

    if response is not None:

        redirect_count = len(
            response.history
        )

        features["Redirect"] = (
            1 if redirect_count >= 2
            else 0
        )

    else:

        features["Redirect"] = 0

    # 20. on_mouseover

    features["on_mouseover"] = int(
        "onmouseover" in page_lower
    )

    # 21. RightClick

    features["RightClick"] = int(
        "event.button==2" in page_lower
        or "contextmenu" in page_lower
        or "return false" in page_lower
    )

    # 22. popUpWidnow

    features["popUpWidnow"] = int(
        "window.open" in page_lower
    )

    # 23. Iframe
    iframes = soup.find_all(
        "iframe"
    )

    hidden_iframe = False

    for iframe in iframes:

        style = iframe.get(
            "style",
            ""
        ).lower()

        if (
            "display:none" in style
            or "visibility:hidden" in style
            or "width:0" in style
            or "height:0" in style
        ):

            hidden_iframe = True

    features["Iframe"] = int(
        len(iframes) > 0
        or hidden_iframe
    )

    # 24. age_of_domain

    try:

        import whois
        from datetime import datetime

        info = whois.whois(domain)

        creation = info.creation_date

        if isinstance(creation, list):

            creation = creation[0]

        if creation:

            age_days = (
                datetime.utcnow()
                - creation.replace(
                    tzinfo=None
                )
            ).days

            if age_days < 180:

                features["age_of_domain"] = -1

            else:

                features["age_of_domain"] = 1

        else:

            features["age_of_domain"] = 0

    except Exception:

        features["age_of_domain"] = 0

    # 25. DNSRecord

    try:

        socket.gethostbyname(
            hostname
        )

        features["DNSRecord"] = 1

    except Exception:

        features["DNSRecord"] = 0

    # Reputation-based features
    features["web_traffic"] = 0
    features["Page_Rank"] = 0
    features["Google_Index"] = 0
    features["Links_pointing_to_page"] = 0
    features["Statistical_report"] = 0


    return features

# SIDEBAR
with st.sidebar:

    st.markdown(
        "# 🛡️ Phishing Detector"
    )

    st.markdown("---")

    st.markdown(
        "### About"
    )

    st.write(
        """
        A Machine Learning application that analyzes
        website characteristics and predicts whether
        a website is likely legitimate or phishing.
        """
    )

    st.markdown("---")

    st.markdown(
        "### Dataset"
    )

    st.write("UCI Phishing Websites")
    st.write("30 Features")
    st.write("11,055 Instances")

    st.markdown("---")

    st.markdown(
        "### Model"
    )

    st.write(
        "Saved using Joblib"
    )

# HEADER


st.markdown(
    '<div class="main-title">'
    '🛡️ Phishing Website Detection'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Machine Learning Based Website Security Analysis'
    '</div>',
    unsafe_allow_html=True
)

# URL INPUT


st.markdown(
    '<div class="card">',
    unsafe_allow_html=True
)

st.markdown(
    "### 🔗 Enter Website URL"
)

st.write(
    "Enter the website URL you want to analyze."
)

url = st.text_input(
    "Website URL",
    placeholder="https://example.com",
    label_visibility="collapsed"
)

st.markdown(
    "</div>",
    unsafe_allow_html=True
)

# ANALYZE BUTTON

st.markdown("")

analyze = st.button(
    "🔍 ANALYZE WEBSITE"
)

# ANALYSIS

if analyze:

    if not url.strip():

        st.warning(
            "Please enter a website URL first."
        )

        st.stop()

    try:

        with st.spinner(
            "Analyzing website features..."
        ):

            extracted_features = extract_features(
                url
            )

        # Create DataFrame
       
        input_df = pd.DataFrame(
            [extracted_features]
        )

        # SAME PREPROCESSING USED DURING TRAINING

        input_df = pd.get_dummies(
            input_df,
            drop_first=True
        )
        # MATCH MODEL FEATURES
       

        input_df = input_df.reindex(
            columns=feature_names,
            fill_value=0
        )

        # Convert to numeric
        input_df = input_df.astype(float)

        # Prediction from the trained model
        raw_prediction = model.predict(
            input_df
        )[0]

        # Probability
        phishing_probability = 0.0
        confidence = None

        if hasattr(
            model,
            "predict_proba"
        ):

            probabilities = model.predict_proba(
                input_df
            )[0]

            class_index = 1 if 1 in model.classes_ else 0
            phishing_probability = float(
                probabilities[class_index]
            )

            confidence = (
                float(
                    np.max(probabilities)
                )
                * 100
            )

        heuristic_risk = phishing_risk_score(
            url,
            extracted_features
        )

        # The saved model is trained with 0=Legitimate and 1=Phishing.
        # Add a safety override so obvious phishing patterns are still flagged.
        if heuristic_risk >= 0.6:
            prediction = 1
        elif phishing_probability >= 0.55:
            prediction = 1
        else:
            prediction = 0

        # Final confidence should reflect the phishing likelihood, not the max class confidence.
        if confidence is not None:
            confidence = max(
                float(phishing_probability * 100),
                float(heuristic_risk * 100)
            )

        # RESULT
        st.markdown("---")

        if prediction == 1:

            st.markdown(
                """
                <div class="phishing">
                    <div class="result-title">
                        ⚠️ PHISHING WEBSITE
                    </div>

                    <div class="result-text">
                        The analysis found strong phishing indicators such as
                        suspicious URL structure, shortened links, or risky redirects.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                """
                <div class="safe">
                    <div class="result-title">
                        ✅ LEGITIMATE WEBSITE
                    </div>

                    <div class="result-text">
                        The analysis did not find strong phishing indicators for this domain.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


        # Confidence
        if confidence is not None:

            st.markdown(
                "### 📊 Prediction Confidence"
            )

            st.progress(
                min(
                    int(confidence),
                    100
                )
            )

            st.metric(
                "Confidence",
                f"{confidence:.2f}%"
            )

        # FEATURE DETAILS

        with st.expander(
            "🔬 View Extracted Features"
        ):

            feature_table = pd.DataFrame(
                {
                    "Feature": input_df.columns,
                    "Value": input_df.iloc[0].values
                }
            )

            st.dataframe(
                feature_table,
                use_container_width=True,
                hide_index=True
            )


    except Exception as error:

        st.error(
            "The website could not be analyzed."
        )

        st.exception(error)

# FOOTER

st.markdown(
    """
    <div class="subtitle">
        🛡️ Phishing Website Detection |
        Machine Learning Project
    </div>
    """,
    unsafe_allow_html=True
)
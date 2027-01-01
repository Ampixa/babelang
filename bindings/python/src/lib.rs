use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use ::babelang as core;

#[pyclass(name = "Info", frozen)]
#[derive(Clone)]
struct PyInfo {
    #[pyo3(get)]
    code: String,
    #[pyo3(get)]
    iso639_1: Option<String>,
    #[pyo3(get)]
    name: String,
    #[pyo3(get)]
    script: String,
    #[pyo3(get)]
    script_code: String,
    #[pyo3(get)]
    confidence: f64,
    #[pyo3(get)]
    is_reliable: bool,
}

impl From<core::Info> for PyInfo {
    fn from(i: core::Info) -> Self {
        Self {
            code: i.code().to_string(),
            iso639_1: i.iso639_1,
            name: i.name,
            script: i.script.name().to_string(),
            script_code: i.script.iso15924().to_string(),
            confidence: i.confidence,
            is_reliable: i.is_reliable,
        }
    }
}

#[pymethods]
impl PyInfo {
    fn __repr__(&self) -> String {
        format!(
            "Info(code={:?}, name={:?}, script={:?}, confidence={:.4}, is_reliable={})",
            self.code, self.name, self.script, self.confidence, self.is_reliable
        )
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let dict = pyo3::types::PyDict::new(py);
        dict.set_item("code", &self.code)?;
        dict.set_item("iso639_1", &self.iso639_1)?;
        dict.set_item("name", &self.name)?;
        dict.set_item("script", &self.script)?;
        dict.set_item("script_code", &self.script_code)?;
        dict.set_item("confidence", self.confidence)?;
        dict.set_item("is_reliable", self.is_reliable)?;
        Ok(dict.into_any().unbind())
    }
}

#[pyclass(name = "LangInfo", frozen)]
#[derive(Clone)]
struct PyLangInfo {
    #[pyo3(get)]
    code: String,
    #[pyo3(get)]
    iso639_1: Option<String>,
    #[pyo3(get)]
    name: String,
    #[pyo3(get)]
    primary_script: String,
}

impl From<&core::LangInfo> for PyLangInfo {
    fn from(l: &core::LangInfo) -> Self {
        Self {
            code: l.code.clone(),
            iso639_1: l.iso639_1.clone(),
            name: l.name.clone(),
            primary_script: l.primary_script.name().to_string(),
        }
    }
}

#[pymethods]
impl PyLangInfo {
    fn __repr__(&self) -> String {
        format!(
            "LangInfo(code={:?}, iso639_1={:?}, name={:?}, primary_script={:?})",
            self.code, self.iso639_1, self.name, self.primary_script
        )
    }
}

#[pyclass(name = "Detector")]
struct PyDetector {
    inner: core::Detector,
}

#[pymethods]
impl PyDetector {
    #[new]
    #[pyo3(signature = (allowlist=None, denylist=None))]
    fn new(allowlist: Option<Vec<String>>, denylist: Option<Vec<String>>) -> Self {
        let mut det = core::Detector::new();
        if let Some(a) = allowlist {
            det = det.allowlist(a.iter().map(|s| s.as_str()));
        } else if let Some(d) = denylist {
            det = det.denylist(d.iter().map(|s| s.as_str()));
        }
        Self { inner: det }
    }

    #[staticmethod]
    #[pyo3(signature = (data, allowlist=None, denylist=None))]
    fn from_bytes(
        data: &[u8],
        allowlist: Option<Vec<String>>,
        denylist: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let mut det = core::Detector::from_bytes(data)
            .map_err(|e| PyValueError::new_err(format!("invalid BLM1 model: {}", e)))?;
        if let Some(a) = allowlist {
            det = det.allowlist(a.iter().map(|s| s.as_str()));
        } else if let Some(d) = denylist {
            det = det.denylist(d.iter().map(|s| s.as_str()));
        }
        Ok(Self { inner: det })
    }

    fn detect(&self, py: Python<'_>, text: &str) -> Option<PyInfo> {
        let det = &self.inner;
        py.allow_threads(|| det.detect(text)).map(PyInfo::from)
    }

    fn detect_lang(&self, py: Python<'_>, text: &str) -> Option<String> {
        let det = &self.inner;
        py.allow_threads(|| det.detect_lang(text))
            .map(|l| l.code().to_string())
    }

    #[pyo3(signature = (text, k=5))]
    fn detect_top_k(&self, py: Python<'_>, text: &str, k: usize) -> Vec<PyInfo> {
        let det = &self.inner;
        py.allow_threads(|| det.detect_top_k(text, k))
            .into_iter()
            .map(PyInfo::from)
            .collect()
    }

    fn detect_batch(&self, py: Python<'_>, texts: Vec<String>) -> Vec<Option<PyInfo>> {
        let det = &self.inner;
        py.allow_threads(|| {
            texts
                .iter()
                .map(|t| det.detect(t).map(PyInfo::from))
                .collect()
        })
    }

    fn languages(&self) -> Vec<PyLangInfo> {
        self.inner.languages().iter().map(PyLangInfo::from).collect()
    }
}

#[pyfunction]
fn detect(py: Python<'_>, text: &str) -> Option<PyInfo> {
    py.allow_threads(|| core::detect(text)).map(PyInfo::from)
}

#[pyfunction]
fn detect_lang(py: Python<'_>, text: &str) -> Option<String> {
    py.allow_threads(|| core::detect_lang(text))
        .map(|l| l.code().to_string())
}

#[pyfunction]
#[pyo3(signature = (text, k=5))]
fn detect_top_k(py: Python<'_>, text: &str, k: usize) -> Vec<PyInfo> {
    py.allow_threads(|| core::detect_top_k(text, k))
        .into_iter()
        .map(PyInfo::from)
        .collect()
}

#[pyfunction]
fn detect_script(text: &str) -> Option<String> {
    core::detect_script(text).map(|s| s.name().to_string())
}

#[pyfunction]
fn supported_languages() -> Vec<PyLangInfo> {
    core::supported_languages()
        .iter()
        .map(PyLangInfo::from)
        .collect()
}

#[pymodule]
fn babelang(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyInfo>()?;
    m.add_class::<PyLangInfo>()?;
    m.add_class::<PyDetector>()?;
    m.add_function(wrap_pyfunction!(detect, m)?)?;
    m.add_function(wrap_pyfunction!(detect_lang, m)?)?;
    m.add_function(wrap_pyfunction!(detect_top_k, m)?)?;
    m.add_function(wrap_pyfunction!(detect_script, m)?)?;
    m.add_function(wrap_pyfunction!(supported_languages, m)?)?;
    Ok(())
}

use bytes::Bytes;
use serde::Serialize;

use crate::client::Response;
use crate::client::handle::Client;
use crate::error::ProximaError;
use crate::pipe::method::Method;
use crate::request::Request as ProximaRequest;
use crate::{HeaderList, IntoHeaderBytes};

/// fluent request builder. every part is held as bytes from the call
/// ([`Method`], [`Bytes`] path, [`HeaderList`] headers and query): a `&str` is copied into
/// `Bytes` once at the call, `String`, `Vec<u8>` and `Bytes` move in; `send` converts nothing.
pub struct RequestBuilder {
    client: Client,
    method: Method,
    path: Bytes,
    headers: HeaderList,
    query: HeaderList,
    body: Option<Bytes>,
}

impl RequestBuilder {
    pub(crate) fn new(
        client: Client,
        method: impl Into<Method>,
        path: impl IntoHeaderBytes,
    ) -> Self {
        Self {
            client,
            method: method.into(),
            path: path.into_header_bytes(),
            headers: HeaderList::new(),
            query: HeaderList::new(),
            body: None,
        }
    }

    #[must_use]
    pub fn method(&self) -> &Method {
        &self.method
    }

    #[must_use]
    pub fn path(&self) -> &[u8] {
        &self.path
    }

    /// case-insensitive replace-or-append (see [`HeaderList::insert`]).
    #[must_use]
    pub fn header(mut self, name: impl IntoHeaderBytes, value: impl IntoHeaderBytes) -> Self {
        self.headers.insert(name, value);
        self
    }

    #[must_use]
    pub fn query(mut self, name: impl IntoHeaderBytes, value: impl IntoHeaderBytes) -> Self {
        self.query.insert(name, value);
        self
    }

    #[must_use]
    pub fn body(mut self, body: impl Into<Bytes>) -> Self {
        self.body = Some(body.into());
        self
    }

    pub fn json<T: Serialize>(mut self, value: &T) -> Result<Self, ProximaError> {
        let bytes = serde_json::to_vec(value)
            .map_err(|err| ProximaError::Encode(format!("client json: {err}")))?;
        if !self.headers.contains_key("content-type") {
            self.headers.insert("content-type", "application/json");
        }
        self.body = Some(Bytes::from(bytes));
        Ok(self)
    }

    #[must_use]
    pub fn text(mut self, body: impl Into<String>) -> Self {
        let text: String = body.into();
        if !self.headers.contains_key("content-type") {
            self.headers
                .insert("content-type", "text/plain; charset=utf-8");
        }
        self.body = Some(Bytes::from(text));
        self
    }

    pub async fn send(self) -> Result<Response, ProximaError> {
        let mut builder = ProximaRequest::builder()
            .method(self.method)
            .path(self.path);
        for (name, value) in self.headers.iter() {
            builder = builder.header(name.clone(), value.clone());
        }
        for (name, value) in self.query.iter() {
            builder = builder.query_param(name.clone(), value.clone());
        }
        if let Some(body) = self.body {
            builder = builder.body(body);
        }
        let request = builder.build()?;

        // one dispatch seam (shared with `impl Pipe for Client`): on-worker calls
        // the handle directly; off-worker hops onto the client's runtime.
        let response = self.client.dispatch(request).await?;
        Ok(Response::from_proxima(response))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use serde_json::json;

    fn synth_client() -> Client {
        Client::from_value(json!({
            "synth": { "status": 200, "body": "ok" },
        }))
        .expect("build")
    }

    #[proxima::test]
    async fn header_chaining_propagates_to_outgoing_request() {
        let request = synth_client()
            .call("GET", "/x")
            .header("x-trace", "abc")
            .query("a", "1");
        assert_eq!(request.method(), "GET");
        assert_eq!(request.path(), b"/x");
        assert_eq!(request.headers.get_str("x-trace"), Some("abc"));
        assert_eq!(request.query.get_str("a"), Some("1"));
    }

    #[proxima::test]
    async fn json_sets_content_type_and_body() {
        let request = synth_client()
            .call("POST", "/")
            .json(&json!({ "x": 1 }))
            .expect("json");
        assert_eq!(
            request.headers.get_str("content-type"),
            Some("application/json"),
        );
        assert!(request.body.is_some());
    }

    #[proxima::test]
    async fn json_does_not_override_a_caller_set_content_type() {
        let request = synth_client()
            .call("POST", "/v1/events")
            .header("Content-Type", "application/vnd.api+json")
            .json(&json!({ "type": "events" }))
            .expect("json");
        assert_eq!(
            request.headers.get_str("content-type"),
            Some("application/vnd.api+json"),
        );
        assert_eq!(request.headers.iter().count(), 1);
    }

    #[proxima::test]
    async fn repeated_header_differing_only_in_case_keeps_the_last_value() {
        let request = synth_client()
            .call("GET", "/")
            .header("Accept", "text/html")
            .header("accept", "application/json");
        assert_eq!(request.headers.iter().count(), 1);
        assert_eq!(request.headers.get_str("ACCEPT"), Some("application/json"));
    }

    #[proxima::test]
    async fn static_str_string_and_bytes_paths_build_the_same_request() {
        let client = synth_client();
        let from_static = client.get("/v1/items?page=2");
        let from_string = client.get(String::from("/v1/items?page=2"));
        let from_bytes = client.get(Bytes::from_static(b"/v1/items?page=2"));
        assert_eq!(from_static.path(), from_string.path());
        assert_eq!(from_static.path(), from_bytes.path());
        assert_eq!(from_static.method(), from_bytes.method());
    }

    #[proxima::test]
    async fn send_dispatches_through_pipe_and_returns_response() {
        let response = synth_client().call("GET", "/").send().await.expect("send");
        assert_eq!(response.status(), 200);
        let text = response.text().await.expect("text");
        assert_eq!(text, "ok");
    }
}

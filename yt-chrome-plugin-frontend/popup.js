document.addEventListener("DOMContentLoaded", async () => {
  const outputDiv = document.getElementById("output");
  document.getElementById("settings-link")?.addEventListener("click", () => chrome.runtime.openOptionsPage());

  const { apiKey: API_KEY, apiUrl, backendApiKey: BACKEND_API_KEY } = await chrome.storage.sync.get(["apiKey", "apiUrl", "backendApiKey"]);
  const API_URL = (apiUrl || "").replace(/\/+$/, "");
  const BACKEND_HEADERS = BACKEND_API_KEY
    ? { "Content-Type": "application/json", "X-API-Key": BACKEND_API_KEY }
    : { "Content-Type": "application/json" };

  if (!API_KEY || !API_URL) {
    outputDiv.innerHTML = `
      <p>Set your YouTube Data API key and backend URL in extension settings.</p>
      <button id="open-options">Open Settings</button>`;
    document.getElementById("open-options").addEventListener("click", () => chrome.runtime.openOptionsPage());
    return;
  }

  const step = (text, state = "loading") => {
    const color = state === "error" ? "#ff5252" : state === "success" ? "#4caf50" : "#cccccc";
    outputDiv.innerHTML += `<p style="color:${color}">${text}</p>`;
  };

  const retry = async (fn, retries = 2, waitMs = 800) => {
    let lastErr;
    for (let attempt = 0; attempt <= retries; attempt++) {
      try {
        return await fn();
      } catch (error) {
        lastErr = error;
        if (attempt < retries) {
          await new Promise((resolve) => setTimeout(resolve, waitMs * (attempt + 1)));
        }
      }
    }
    throw lastErr;
  };

  chrome.tabs.query({ active: true, currentWindow: true }, async (tabs) => {
    const url = tabs[0]?.url || "";
    const youtubeRegex = /^https:\/\/(?:www\.)?youtube\.com\/watch\?v=([\w-]{11})/;
    const match = url.match(youtubeRegex);

    if (!(match && match[1])) {
      outputDiv.innerHTML = "<p>This is not a valid YouTube watch URL.</p>";
      return;
    }

    const videoId = match[1];
    outputDiv.innerHTML = `<div class="section-title">YouTube Video ID</div><p>${videoId}</p>`;

    try {
      step("Fetching comments...");
      const comments = await retry(() => fetchComments(videoId), 2);
      if (comments.length === 0) {
        step("No comments found for this video.", "error");
        return;
      }
      step(`Fetched ${comments.length} comments.`, "success");

      step("Running sentiment prediction...");
      const predictions = await retry(() => getSentimentPredictions(comments), 2);
      step("Sentiment prediction completed.", "success");

      const sentimentCounts = { "1": 0, "0": 0, "-1": 0 };
      const sentimentData = [];
      const totalSentimentScore = predictions.reduce((sum, item) => sum + parseInt(item.sentiment, 10), 0);
      predictions.forEach((item) => {
        sentimentCounts[item.sentiment] = (sentimentCounts[item.sentiment] || 0) + 1;
        sentimentData.push({ timestamp: item.timestamp, sentiment: parseInt(item.sentiment, 10) });
      });

      const totalComments = comments.length;
      const uniqueCommenters = new Set(comments.map((comment) => comment.authorId)).size;
      const totalWords = comments.reduce((sum, comment) => sum + comment.text.split(/\s+/).filter((word) => word.length > 0).length, 0);
      const avgWordLength = (totalWords / totalComments).toFixed(2);
      const avgSentimentScore = (totalSentimentScore / totalComments).toFixed(2);
      const normalizedSentimentScore = (((parseFloat(avgSentimentScore) + 1) / 2) * 10).toFixed(2);

      outputDiv.innerHTML += `
        <div class="section">
          <div class="section-title">Comment Analysis Summary</div>
          <div class="metrics-container">
            <div class="metric"><div class="metric-title">Total Comments</div><div class="metric-value">${totalComments}</div></div>
            <div class="metric"><div class="metric-title">Unique Commenters</div><div class="metric-value">${uniqueCommenters}</div></div>
            <div class="metric"><div class="metric-title">Avg Comment Length</div><div class="metric-value">${avgWordLength} words</div></div>
            <div class="metric"><div class="metric-title">Avg Sentiment Score</div><div class="metric-value">${normalizedSentimentScore}/10</div></div>
          </div>
        </div>
      `;

      outputDiv.innerHTML += `<div class="section"><div class="section-title">Sentiment Analysis Results</div><div id="chart-container"></div></div>`;
      step("Generating pie chart...");
      await retry(() => fetchAndDisplayImage(`${API_URL}/api/v1/generate_chart`, { sentiment_counts: sentimentCounts }, "chart-container"), 2);
      step("Pie chart generated.", "success");

      outputDiv.innerHTML += `<div class="section"><div class="section-title">Sentiment Trend Over Time</div><div id="trend-graph-container"></div></div>`;
      step("Generating sentiment trend...");
      await retry(() => fetchAndDisplayImage(`${API_URL}/api/v1/generate_trend_graph`, { sentiment_data: sentimentData }, "trend-graph-container"), 2);
      step("Trend graph generated.", "success");

      outputDiv.innerHTML += `<div class="section"><div class="section-title">Comment Wordcloud</div><div id="wordcloud-container"></div></div>`;
      step("Generating wordcloud...");
      await retry(() => fetchAndDisplayImage(`${API_URL}/api/v1/generate_wordcloud`, { comments: comments.map((c) => c.text) }, "wordcloud-container"), 2);
      step("Wordcloud generated.", "success");

      outputDiv.innerHTML += `
        <div class="section">
          <div class="section-title">Top 25 Comments with Sentiments</div>
          <ul class="comment-list">
            ${predictions.slice(0, 25).map((item, index) => `
              <li class="comment-item">
                <span>${index + 1}. ${item.comment}</span><br>
                <span class="comment-sentiment">Sentiment: ${item.sentiment}</span>
              </li>`).join("")}
          </ul>
        </div>`;
    } catch (error) {
      console.error("Pipeline failed:", error);
      step(error.message || "Unexpected error while analyzing comments.", "error");
    }
  });

  async function fetchComments(videoId) {
    const comments = [];
    let pageToken = "";
    while (comments.length < 500) {
      const response = await fetch(`https://www.googleapis.com/youtube/v3/commentThreads?part=snippet&videoId=${videoId}&maxResults=100&pageToken=${pageToken}&key=${API_KEY}`);
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error?.message || "Failed to fetch comments from YouTube API.");
      }
      (data.items || []).forEach((item) => {
        comments.push({
          text: item.snippet.topLevelComment.snippet.textOriginal,
          timestamp: item.snippet.topLevelComment.snippet.publishedAt,
          authorId: item.snippet.topLevelComment.snippet.authorChannelId?.value || "Unknown",
        });
      });
      pageToken = data.nextPageToken;
      if (!pageToken) break;
    }
    return comments;
  }

  async function getSentimentPredictions(comments) {
    const response = await fetch(`${API_URL}/api/v1/predict_with_timestamps`, {
      method: "POST",
      headers: BACKEND_HEADERS,
      body: JSON.stringify({ comments }),
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error?.message || "Prediction request failed.");
    }
    return result;
  }

  async function fetchAndDisplayImage(url, payload, containerId) {
    const response = await fetch(url, {
      method: "POST",
      headers: BACKEND_HEADERS,
      body: JSON.stringify(payload),
    });
    if (!response.ok) {
      let detail = "";
      try {
        const errPayload = await response.json();
        detail = errPayload.error?.message || "";
      } catch (_) {
        detail = "";
      }
      throw new Error(detail || "Image generation request failed.");
    }
    const blob = await response.blob();
    const imgURL = URL.createObjectURL(blob);
    const img = document.createElement("img");
    img.src = imgURL;
    img.style.width = "100%";
    img.style.marginTop = "20px";
    document.getElementById(containerId).appendChild(img);
  }
});

/* MudraLab Web Push Service Worker (push notification delivery only) */
self.addEventListener("push", function (event) {
  var data = {
    title: "MudraLab ISL Practice Reminder",
    body: "Spend 2 minutes practicing an Indian Sign Language sign to keep your streak alive.",
    url: "/dashboard/"
  };
  if (event.data) {
    try {
      var parsed = event.data.json();
      if (parsed.title) data.title = parsed.title;
      if (parsed.body) data.body = parsed.body;
      if (parsed.url) data.url = parsed.url;
    } catch (e) {
      data.body = event.data.text() || data.body;
    }
  }
  event.waitUntil(
    self.registration.showNotification(data.title, {
      body: data.body,
      data: { url: data.url }
    })
  );
});

self.addEventListener("notificationclick", function (event) {
  event.notification.close();
  var targetUrl = (event.notification.data && event.notification.data.url) || "/dashboard/";
  event.waitUntil(clients.openWindow(targetUrl));
});

/**
 * MudraLab Firebase Authentication (Google Sign-In) & Cloud Firestore Profile Sync.
 * Loads config dynamically from /api/firebase-config/ (backed by FIREBASE_* env vars or local firebase-applet-config.json).
 */

import { initializeApp } from "https://www.gstatic.com/firebasejs/11.6.0/firebase-app.js";
import {
  getAuth,
  GoogleAuthProvider,
  signInWithPopup,
  signOut,
} from "https://www.gstatic.com/firebasejs/11.6.0/firebase-auth.js";
import {
  doc,
  getDoc,
  getDocFromServer,
  getFirestore,
  serverTimestamp,
  updateDoc,
  writeBatch,
} from "https://www.gstatic.com/firebasejs/11.6.0/firebase-firestore.js";

export const OperationType = Object.freeze({
  CREATE: "create",
  UPDATE: "update",
  DELETE: "delete",
  LIST: "list",
  GET: "get",
  WRITE: "write",
});

let appInstance = null;
let authInstance = null;
let dbInstance = null;
let initPromise = null;

function getCsrfToken() {
  const match = document.cookie.match(/(?:^|;\s*)csrftoken=([^;]+)/);
  if (match) return decodeURIComponent(match[1]);
  const input = document.querySelector('input[name="csrfmiddlewaretoken"]');
  return input ? input.value : "";
}

export function handleFirestoreError(error, operationType, path) {
  const currentUser = authInstance ? authInstance.currentUser : null;
  const errInfo = {
    error: error instanceof Error ? error.message : String(error),
    authInfo: {
      userId: currentUser?.uid ?? null,
      email: currentUser?.email ?? null,
      emailVerified: currentUser?.emailVerified ?? null,
      isAnonymous: currentUser?.isAnonymous ?? null,
      tenantId: currentUser?.tenantId ?? null,
      providerInfo:
        currentUser?.providerData?.map((provider) => ({
          providerId: provider.providerId,
          email: provider.email,
        })) || [],
    },
    operationType,
    path,
  };
  console.error("Firestore Error: ", JSON.stringify(errInfo));
  throw new Error(JSON.stringify(errInfo));
}

async function testConnection(db) {
  try {
    await getDocFromServer(doc(db, "test", "connection"));
  } catch (error) {
    if (error instanceof Error && error.message.includes("the client is offline")) {
      console.error("Please check your Firebase configuration.");
    }
  }
}

export async function initFirebaseClient() {
  if (initPromise) return initPromise;
  initPromise = (async () => {
    const resp = await fetch("/api/firebase-config/", { credentials: "same-origin" });
    if (!resp.ok) {
      throw new Error("Firebase configuration unavailable.");
    }
    const cfg = await resp.json();
    if (!cfg.projectId || !cfg.apiKey) {
      throw new Error("Firebase project configuration is incomplete.");
    }
    appInstance = initializeApp({
      apiKey: cfg.apiKey,
      authDomain: cfg.authDomain,
      projectId: cfg.projectId,
      storageBucket: cfg.storageBucket,
      messagingSenderId: cfg.messagingSenderId,
      appId: cfg.appId,
      measurementId: cfg.measurementId || undefined,
    });
    authInstance = getAuth(appInstance);
    const dbId = String(cfg.firestoreDatabaseId || "").trim();
    dbInstance = dbId && dbId !== "(default)" ? getFirestore(appInstance, dbId) : getFirestore(appInstance);
    testConnection(dbInstance);
    return { app: appInstance, auth: authInstance, db: dbInstance, config: cfg };
  })();
  return initPromise;
}

function sanitizeText(val, maxLen, fallback) {
  const cleaned = String(val || "").trim().slice(0, maxLen);
  return cleaned || fallback;
}

async function establishDjangoSession({
  idToken,
  displayName,
  city,
  showOnLeaderboard,
  dpdpConsentAccepted,
  next,
}) {
  const resp = await fetch("/api/auth/firebase-session/", {
    method: "POST",
    credentials: "same-origin",
    headers: {
      "Content-Type": "application/json",
      "X-CSRFToken": getCsrfToken(),
    },
    body: JSON.stringify({
      idToken,
      displayName,
      city,
      showOnLeaderboard,
      dpdpConsentAccepted,
      next: next || "/dashboard/",
    }),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || !data.ok) {
    throw new Error(data.error || "Unable to complete sign-in session.");
  }
  return data;
}

export async function authenticateWithFirestore({
  mode = "signin",
  displayName = "",
  city = "India",
  showOnLeaderboard = true,
  dpdpConsentAccepted = true,
  next = "/dashboard/",
} = {}) {
  const { auth, db } = await initFirebaseClient();
  const provider = new GoogleAuthProvider();
  provider.setCustomParameters({ prompt: "select_account" });

  const credential = await signInWithPopup(auth, provider);
  const user = credential.user;
  const uid = user.uid;
  const idToken = await user.getIdToken(true);

  const safeName = sanitizeText(displayName || user.displayName || "ISL Learner", 80, "ISL Learner");
  const safeCity = sanitizeText(city || "India", 64, "India");
  const publicPath = `users/${uid}`;
  const privatePath = `users/${uid}/private/account`;
  const publicRef = doc(db, "users", uid);
  const privateRef = doc(db, "users", uid, "private", "account");

  let finalProfile = {
    displayName: safeName,
    city: safeCity,
    showOnLeaderboard: Boolean(showOnLeaderboard),
    dpdpConsentAccepted: Boolean(dpdpConsentAccepted),
  };

  let existingSnap = null;
  try {
    existingSnap = await getDoc(publicRef);
  } catch (err) {
    handleFirestoreError(err, OperationType.GET, publicPath);
  }

  if (!existingSnap.exists()) {
    const batch = writeBatch(db);
    batch.set(publicRef, {
      uid,
      displayName: finalProfile.displayName,
      city: finalProfile.city,
      showOnLeaderboard: finalProfile.showOnLeaderboard,
      xpPoints: 0,
      lessonsCompleted: 0,
      currentStreak: 1,
      createdAt: serverTimestamp(),
      updatedAt: serverTimestamp(),
    });
    batch.set(privateRef, {
      uid,
      email: String(user.email || "").trim().slice(0, 160),
      dpdpConsentAccepted: finalProfile.dpdpConsentAccepted,
      createdAt: serverTimestamp(),
      updatedAt: serverTimestamp(),
    });
    try {
      await batch.commit();
    } catch (err) {
      handleFirestoreError(err, OperationType.CREATE, publicPath);
    }
  } else {
    const existingData = existingSnap.data();
    if (mode === "signin") {
      finalProfile = {
        displayName: sanitizeText(existingData.displayName || safeName, 80, "ISL Learner"),
        city: sanitizeText(existingData.city || safeCity, 64, "India"),
        showOnLeaderboard: Boolean(existingData.showOnLeaderboard ?? true),
        dpdpConsentAccepted: true,
      };
      try {
        await updateDoc(publicRef, { updatedAt: serverTimestamp() });
      } catch (err) {
        handleFirestoreError(err, OperationType.UPDATE, publicPath);
      }
    } else {
      try {
        await updateDoc(publicRef, {
          displayName: finalProfile.displayName,
          city: finalProfile.city,
          showOnLeaderboard: finalProfile.showOnLeaderboard,
          updatedAt: serverTimestamp(),
        });
      } catch (err) {
        handleFirestoreError(err, OperationType.UPDATE, publicPath);
      }
    }
  }

  const sessionRes = await establishDjangoSession({
    idToken,
    displayName: finalProfile.displayName,
    city: finalProfile.city,
    showOnLeaderboard: finalProfile.showOnLeaderboard,
    dpdpConsentAccepted: finalProfile.dpdpConsentAccepted,
    next,
  });

  return { ...finalProfile, redirect: sessionRes.redirect || "/dashboard/" };
}

export async function updateFirestoreProfile({ displayName, city, showOnLeaderboard }) {
  const { auth, db } = await initFirebaseClient();
  const user = auth.currentUser;
  if (!user) return;

  const publicPath = `users/${user.uid}`;
  const publicRef = doc(db, "users", user.uid);
  try {
    await updateDoc(publicRef, {
      displayName: sanitizeText(displayName, 80, "ISL Learner"),
      city: sanitizeText(city, 64, "India"),
      showOnLeaderboard: Boolean(showOnLeaderboard),
      updatedAt: serverTimestamp(),
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.UPDATE, publicPath);
  }
}

export async function syncProgressToFirestore({ xpPoints, lessonsCompleted, currentStreak }) {
  const { auth, db } = await initFirebaseClient();
  const user = auth.currentUser;
  if (!user) return;

  const clampedXp = Math.max(0, Math.min(1000000, Number(xpPoints) || 0));
  const clampedLessons = Math.max(0, Math.min(48, Number(lessonsCompleted) || 0));
  const clampedStreak = Math.max(0, Math.min(3650, Number(currentStreak) || 0));

  const publicPath = `users/${user.uid}`;
  const publicRef = doc(db, "users", user.uid);
  try {
    await updateDoc(publicRef, {
      xpPoints: clampedXp,
      lessonsCompleted: clampedLessons,
      currentStreak: clampedStreak,
      updatedAt: serverTimestamp(),
    });
  } catch (err) {
    handleFirestoreError(err, OperationType.UPDATE, publicPath);
  }
}

export async function signOutFirebase() {
  try {
    const { auth } = await initFirebaseClient();
    await signOut(auth);
  } catch (_) {
    // Proceed cleanly with Django session sign-out
  }
}

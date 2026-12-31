import { OAuthCallbackFlow } from "@oh-my-pi/pi-ai/oauth/callback-server";
import type { OAuthCredentials, OAuthLoginCallbacks } from "@oh-my-pi/pi-ai/oauth/types";
import * as oauth from "oauth4webapi";

const CLIENT = { client_id: "oauthc_tinfoil_omp" };
const SERVER = {
	issuer: "https://api.tinfoil.sh",
	authorization_endpoint: "https://dash.tinfoil.sh/oauth/authorize",
	token_endpoint: "https://api.tinfoil.sh/oauth/token",
};
const CALLBACK = { preferredPort: 0, callbackHostname: "127.0.0.1", callbackPath: "/oauth/callback" };
const TOKEN_TIMEOUT_MS = 15_000;
const MS_PER_SECOND = 1000;
const HTTP_TOO_MANY_REQUESTS = 429;
const SECONDS_PER_MINUTE = 60;
const MINUTES_PER_HOUR = 60;
const MINUTES_PER_DAY = 24 * MINUTES_PER_HOUR;
const ISO_UTC_MINUTES_LENGTH = 16;
const ISO_UTC_SECONDS_LENGTH = 19;

function tokenOptions(signal?: AbortSignal) {
	const timeout = AbortSignal.timeout(TOKEN_TIMEOUT_MS);
	return { signal: signal ? AbortSignal.any([signal, timeout]) : timeout };
}

const BILLING_CHOICE = "choose";
const CREDIT_BILLING = "api_credits";
const API_KEY_PREFIX = "tk_";
const NO_EXPIRATION = Date.parse("9999-12-31T23:59:59Z");
const RETRY_HEADROOM_MS = 5 * SECONDS_PER_MINUTE * MS_PER_SECOND;
const refreshes = new Map<string, Promise<OAuthCredentials>>();

function subscriptionExpiry(expiresInSeconds: number): number {
	const lifetimeMs = expiresInSeconds * MS_PER_SECOND;
	const headroomMs = Math.min(RETRY_HEADROOM_MS, Math.floor(lifetimeMs / 2));
	return Date.now() + lifetimeMs - headroomMs;
}

function loginCredential(tokens: oauth.TokenEndpointResponse): OAuthCredentials {
	if (tokens.billing !== CREDIT_BILLING) return credential(tokens);
	if (tokens.token_type !== "bearer" || !tokens.access_token.startsWith(API_KEY_PREFIX) ||
		typeof tokens.account_id !== "string" || !tokens.account_id ||
		tokens.refresh_token !== undefined || (tokens.expires_in !== undefined && tokens.expires_in <= 0)) {
		throw new Error("Invalid Tinfoil API credit grant.");
	}
	return {
		access: tokens.access_token, refresh: "", accountId: tokens.account_id,
		expires: tokens.expires_in === undefined ? NO_EXPIRATION : Date.now() + tokens.expires_in * MS_PER_SECOND,
	};
}

function credential(tokens: oauth.TokenEndpointResponse): OAuthCredentials {
	if (tokens.access_token.startsWith(API_KEY_PREFIX) || !tokens.refresh_token || !tokens.expires_in || tokens.token_type !== "bearer") {
		throw new Error("Tinfoil returned incomplete credentials. Run /login again.");
	}
	return {
		access: tokens.access_token,
		refresh: tokens.refresh_token,
		expires: subscriptionExpiry(tokens.expires_in),
	};
}

function formatDuration(remainingMs: number): string {
	const totalSeconds = Math.max(1, Math.ceil(remainingMs / MS_PER_SECOND));
	if (totalSeconds < SECONDS_PER_MINUTE) return `${totalSeconds}s`;
	const totalMinutes = Math.ceil(totalSeconds / SECONDS_PER_MINUTE);
	const days = Math.floor(totalMinutes / MINUTES_PER_DAY);
	const hours = Math.floor((totalMinutes % MINUTES_PER_DAY) / MINUTES_PER_HOUR);
	const minutes = totalMinutes % MINUTES_PER_HOUR;
	if (days > 0) return hours > 0 ? `${days}d ${hours}h` : `${days}d`;
	if (hours > 0) return minutes > 0 ? `${hours}h ${minutes}m` : `${hours}h`;
	return `${minutes}m`;
}

function formatResetUtc(date: Date): string {
	const length = date.getUTCSeconds() === 0 ? ISO_UTC_MINUTES_LENGTH : ISO_UTC_SECONDS_LENGTH;
	return `${date.toISOString().slice(0, length).replace("T", " ")} UTC`;
}

async function parseResetTime(response: Response): Promise<Date | undefined> {
	try {
		const body = (await response.json()) as { resets_at?: unknown } | null;
		if (body && typeof body.resets_at === "string") {
			const parsed = Date.parse(body.resets_at);
			if (Number.isFinite(parsed)) return new Date(parsed);
		}
	} catch {
		// Fall back to Retry-After header when the body is empty or not JSON.
	}
	const retryAfter = response.headers.get("retry-after")?.trim();
	if (!retryAfter) return undefined;
	if (/^\d+$/.test(retryAfter)) {
		const seconds = Number(retryAfter);
		if (Number.isFinite(seconds)) return new Date(Date.now() + seconds * MS_PER_SECOND);
	}
	const parsed = Date.parse(retryAfter);
	return Number.isFinite(parsed) ? new Date(parsed) : undefined;
}

async function checkAllowance(response: Response) {
	if (response.status !== HTTP_TOO_MANY_REQUESTS) return response;
	const resetAt = await parseResetTime(response);
	if (!resetAt) {
		throw new Error("Tinfoil subscription usage limit reached. Check your allowance in Billing.");
	}
	const remainingMs = resetAt.getTime() - Date.now();
	const utc = formatResetUtc(resetAt);
	const when = remainingMs > 0 ? `in ${formatDuration(remainingMs)} (${utc})` : `at ${utc}`;
	throw new Error(`Tinfoil subscription usage limit reached. Resets ${when}. Check your allowance in Billing.`);
}

class SubscriptionLogin extends OAuthCallbackFlow {
	readonly verifier = oauth.generateRandomCodeVerifier();

	async generateAuthUrl(state: string, redirectUri: string) {
		const url = new URL(SERVER.authorization_endpoint);
		url.search = new URLSearchParams({
			client_id: CLIENT.client_id,
			response_type: "code",
			billing: BILLING_CHOICE,
			scope: "inference:api offline_access",
			redirect_uri: redirectUri,
			code_challenge: await oauth.calculatePKCECodeChallenge(this.verifier),
			code_challenge_method: "S256",
			state,
		}).toString();
		return { url: url.href, instructions: "Choose how to pay for omp in your browser and approve access." };
	}

	async exchangeToken(code: string, state: string, redirectUri: string) {
		// omp passes only callbacks that match the state of this loopback listener.
		const params = oauth.validateAuthResponse(SERVER, CLIENT, new URLSearchParams({ code, state }), state);
		const response = await oauth.authorizationCodeGrantRequest(
			SERVER, CLIENT, oauth.None(), params, redirectUri, this.verifier,
			{ ...tokenOptions(this.ctrl.signal), additionalParameters: { billing: BILLING_CHOICE } },
		);
		return loginCredential(await oauth.processAuthorizationCodeResponse(SERVER, CLIENT, await checkAllowance(response)));
	}
}

export function loginSubscription(callbacks: OAuthLoginCallbacks) {
	return new SubscriptionLogin({ ...callbacks, onManualCodeInput: undefined }, CALLBACK).login();
}

function awaitWithSignal<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
	if (!signal) return promise;
	signal.throwIfAborted();
	let onAbort: (() => void) | undefined;
	const aborted = new Promise<never>((_, reject) => {
		onAbort = () => reject(signal.reason ?? new DOMException("This operation was aborted", "AbortError"));
		signal.addEventListener("abort", onAbort, { once: true });
	});
	return Promise.race([promise, aborted]).finally(() => {
		if (onAbort) signal.removeEventListener("abort", onAbort);
	});
}

export async function refreshSubscription(current: OAuthCredentials, signal?: AbortSignal) {
	if (!current.refresh) {
		if (current.expires > Date.now()) return current;
		throw new Error("Tinfoil sign-in ended (invalid_grant). Run /login again.");
	}
	signal?.throwIfAborted();
	const key = current.refresh;
	let pending = refreshes.get(key);
	if (!pending) {
		pending = (async () => {
			const response = await oauth.refreshTokenGrantRequest(SERVER, CLIENT, oauth.None(), key, tokenOptions());
			try {
				return credential(await oauth.processRefreshTokenResponse(SERVER, CLIENT, await checkAllowance(response)));
			} catch (error) {
				if (!(error instanceof oauth.ResponseBodyError)) throw error;
				// omp disables the credential when the message names the OAuth error, such as invalid_grant.
				throw new Error(`Tinfoil sign-in ended (${error.error}). Run /login again.`, { cause: error });
			}
		})().finally(() => refreshes.delete(key));
		refreshes.set(key, pending);
	}
	return awaitWithSignal(pending, signal);
}

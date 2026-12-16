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

function tokenOptions(signal?: AbortSignal) {
	const timeout = AbortSignal.timeout(TOKEN_TIMEOUT_MS);
	return { signal: signal ? AbortSignal.any([signal, timeout]) : timeout };
}

function credential(tokens: oauth.TokenEndpointResponse): OAuthCredentials {
	if (!tokens.refresh_token || !tokens.expires_in || tokens.token_type !== "bearer") {
		throw new Error("Tinfoil returned incomplete credentials. Run /login again.");
	}
	return {
		access: tokens.access_token,
		refresh: tokens.refresh_token,
		expires: Date.now() + tokens.expires_in * MS_PER_SECOND,
	};
}

function checkAllowance(response: Response) {
	if (response.status === 429) throw new Error("Tinfoil Max usage limit reached. Check your allowance in Billing.");
	return response;
}

class MaxLogin extends OAuthCallbackFlow {
	readonly verifier = oauth.generateRandomCodeVerifier();

	async generateAuthUrl(state: string, redirectUri: string) {
		const url = new URL(SERVER.authorization_endpoint);
		url.search = new URLSearchParams({
			client_id: CLIENT.client_id,
			response_type: "code",
			scope: "inference:api offline_access",
			redirect_uri: redirectUri,
			code_challenge: await oauth.calculatePKCECodeChallenge(this.verifier),
			code_challenge_method: "S256",
			state,
		}).toString();
		return { url: url.href, instructions: "Approve omp in your browser with your Tinfoil Max account." };
	}

	async exchangeToken(code: string, state: string, redirectUri: string) {
		// omp passes only callbacks that match the state of this loopback listener.
		const params = oauth.validateAuthResponse(SERVER, CLIENT, new URLSearchParams({ code, state }), state);
		const response = await oauth.authorizationCodeGrantRequest(
			SERVER, CLIENT, oauth.None(), params, redirectUri, this.verifier, tokenOptions(this.ctrl.signal),
		);
		return credential(await oauth.processAuthorizationCodeResponse(SERVER, CLIENT, checkAllowance(response)));
	}
}

export function loginMax(callbacks: OAuthLoginCallbacks) {
	return new MaxLogin({ ...callbacks, onManualCodeInput: undefined }, CALLBACK).login();
}

export async function refreshMax(current: OAuthCredentials, signal?: AbortSignal) {
	const response = await oauth.refreshTokenGrantRequest(SERVER, CLIENT, oauth.None(), current.refresh, tokenOptions(signal));
	try {
		return credential(await oauth.processRefreshTokenResponse(SERVER, CLIENT, checkAllowance(response)));
	} catch (error) {
		if (!(error instanceof oauth.ResponseBodyError)) throw error;
		// omp disables the credential when the message names the OAuth error, such as invalid_grant.
		throw new Error(`Tinfoil Max sign-in ended (${error.error}). Run /login again.`, { cause: error });
	}
}

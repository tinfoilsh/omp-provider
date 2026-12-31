import { expect, test } from "bun:test";
import { isDefinitiveOAuthFailure } from "@oh-my-pi/pi-ai/error/auth-classify";
import { createHash } from "node:crypto";
import { loginSubscription, refreshSubscription } from "./subscription.ts";

test.each(["subscription", "api_credits"])("omp honors the %s browser grant", async billing => {
	const local = globalThis.fetch;
	const forms: URLSearchParams[] = [];
	const controller = new AbortController();
	const launch = Promise.withResolvers<string>();
	try {
		globalThis.fetch = Object.assign(async (endpoint: RequestInfo | URL, init?: RequestInit) => {
			expect(String(endpoint)).toBe("https://api.tinfoil.sh/oauth/token");
			forms.push(new URLSearchParams(String(init?.body)));
			if (billing === "api_credits") {
				return Response.json({ token_type: "Bearer", billing, account_id: "user_omp", access_token: "tk_test_credits" });
			}
			return Response.json({
				access_token: `access-${forms.length}`, refresh_token: `refresh-${forms.length}`,
				token_type: "Bearer", expires_in: 900,
			});
		}, { preconnect: local.preconnect });
		const login = loginSubscription({
			onAuth: ({ url }) => launch.resolve(url),
			onPrompt: async () => { throw new Error("unexpected prompt"); },
			signal: controller.signal,
		});
		const url = new URL(await launch.promise);
		expect(url.searchParams.get("billing")).toBe("choose");
		const redirect = new URL(url.searchParams.get("redirect_uri")!);
		expect(redirect.hostname).toBe("127.0.0.1");
		expect(redirect.pathname).toBe("/oauth/callback");
		await local(`${redirect}?state=wrong&code=bad`);
		expect(forms).toHaveLength(0);
		await local(`${redirect}?state=${url.searchParams.get("state")}&code=grant`);
		const grant = await login;
		expect(forms[0].get("billing")).toBe("choose");
		expect(forms[0].get("client_id")).toBe("oauthc_tinfoil_omp");
		expect(forms[0].get("code")).toBe("grant");
		expect(forms[0].get("redirect_uri")).toBe(redirect.href);
		expect(createHash("sha256").update(forms[0].get("code_verifier")!).digest("base64url")).toBe(url.searchParams.get("code_challenge"));
		if (billing === "api_credits") {
			expect(grant.refresh).toBe("");
			expect(grant.access).toBe("tk_test_credits");
			expect(grant.accountId).toBe("user_omp");
			expect(await refreshSubscription(grant)).toEqual(grant);
			expect(forms).toHaveLength(1);
			await expect(refreshSubscription({ ...grant, expires: 0 })).rejects.toThrow("invalid_grant");
			expect(forms).toHaveLength(1);
			return;
		}
		const beforeRefresh = Date.now();
		const next = await refreshSubscription(grant);
		const afterRefresh = Date.now();
		expect(forms[1].get("refresh_token")).toBe("refresh-1");
		expect(next.access).toBe("access-2");
		expect(next.refresh).toBe("refresh-2");
		expect(next.expires).toBeGreaterThanOrEqual(beforeRefresh + 600_000);
		expect(next.expires).toBeLessThanOrEqual(afterRefresh + 600_000);
		const canceled = new AbortController();
		const firstCall = refreshSubscription(next, canceled.signal);
		const secondCall = refreshSubscription(next);
		canceled.abort(new Error("caller canceled"));
		await expect(firstCall).rejects.toThrow("caller canceled");
		expect((await secondCall).refresh).toBe("refresh-3");
		expect(forms).toHaveLength(3);
	} finally {
		globalThis.fetch = local;
		controller.abort();
	}
});

test("omp gives up on a renewal Tinfoil rejects and asks for a new sign-in", async () => {
	const local = globalThis.fetch;
	try {
		globalThis.fetch = Object.assign(async () => Response.json({ error: "invalid_grant" }, { status: 400 }), { preconnect: local.preconnect });
		const failure = await refreshSubscription({ access: "access-1", refresh: "refresh-1", expires: Date.now() }).catch(error => error);
		expect(failure.message).toBe("Tinfoil sign-in ended (invalid_grant). Run /login again.");
		expect(isDefinitiveOAuthFailure(failure.message)).toBe(true);
	} finally {
		globalThis.fetch = local;
	}
});

test("omp includes the reset time on 429 allowance errors from resets_at or Retry-After", async () => {
	const local = globalThis.fetch;
	const originalNow = Date.now;
	const grant = { access: "access-1", refresh: "refresh-1", expires: 0 };
	try {
		Date.now = () => Date.parse("2026-12-25T15:30:00Z");

		globalThis.fetch = Object.assign(
			async () => Response.json(
				{ error: "temporarily_unavailable", resets_at: "2026-12-25T17:45:00Z" },
				{ status: 429, headers: { "Retry-After": "60" } },
			),
			{ preconnect: local.preconnect },
		);
		const fromBody = await refreshSubscription(grant).catch(error => error);
		expect(fromBody.message).toBe("Tinfoil subscription usage limit reached. Resets in 2h 15m (2026-12-25 17:45 UTC). Check your allowance in Billing.");

		globalThis.fetch = Object.assign(
			async () => new Response("rate limited", {
				status: 429,
				headers: { "Retry-After": "1800" },
			}),
			{ preconnect: local.preconnect },
		);
		const fromHeader = await refreshSubscription(grant).catch(error => error);
		expect(fromHeader.message).toBe("Tinfoil subscription usage limit reached. Resets in 30m (2026-12-25 16:00 UTC). Check your allowance in Billing.");

		globalThis.fetch = Object.assign(
			async () => new Response("rate limited", {
				status: 429,
				headers: { "Retry-After": "37" },
			}),
			{ preconnect: local.preconnect },
		);
		const fromSecondsHeader = await refreshSubscription(grant).catch(error => error);
		expect(fromSecondsHeader.message).toBe("Tinfoil subscription usage limit reached. Resets in 37s (2026-12-25 15:30:37 UTC). Check your allowance in Billing.");

		globalThis.fetch = Object.assign(
			async () => new Response("", { status: 429 }),
			{ preconnect: local.preconnect },
		);
		const fallback = await refreshSubscription(grant).catch(error => error);
		expect(fallback.message).toBe("Tinfoil subscription usage limit reached. Check your allowance in Billing.");
	} finally {
		Date.now = originalNow;
		globalThis.fetch = local;
	}
});

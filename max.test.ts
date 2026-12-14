import { expect, test } from "bun:test";
import { createHash } from "node:crypto";
import { loginMax, refreshMax } from "./max.ts";

test("omp completes a browser grant and rotates its refresh token", async () => {
	const local = globalThis.fetch;
	const forms: URLSearchParams[] = [];
	const controller = new AbortController();
	const launch = Promise.withResolvers<string>();
	try {
		globalThis.fetch = Object.assign(async (endpoint: RequestInfo | URL, init?: RequestInit) => {
			expect(String(endpoint)).toBe("https://api.tinfoil.sh/oauth/token");
			forms.push(new URLSearchParams(String(init?.body)));
			return Response.json({
				access_token: `access-${forms.length}`, refresh_token: `refresh-${forms.length}`,
				token_type: "Bearer", expires_in: 900,
			});
		}, { preconnect: local.preconnect });
		const login = loginMax({
			onAuth: ({ url }) => launch.resolve(url),
			onPrompt: async () => { throw new Error("unexpected prompt"); },
			signal: controller.signal,
		});
		const url = new URL(await launch.promise);
		const redirect = new URL(url.searchParams.get("redirect_uri")!);
		expect(redirect.hostname).toBe("127.0.0.1");
		expect(redirect.pathname).toBe("/oauth/callback");
		await local(`${redirect}?state=wrong&code=bad`);
		expect(forms).toHaveLength(0);
		await local(`${redirect}?state=${url.searchParams.get("state")}&code=grant`);
		const grant = await login;
		expect(forms[0].get("client_id")).toBe("oauthc_tinfoil_omp");
		expect(forms[0].get("code")).toBe("grant");
		expect(forms[0].get("redirect_uri")).toBe(redirect.href);
		expect(createHash("sha256").update(forms[0].get("code_verifier")!).digest("base64url")).toBe(url.searchParams.get("code_challenge"));
		const next = await refreshMax(grant);
		expect(forms[1].get("refresh_token")).toBe("refresh-1");
		expect(next.access).toBe("access-2");
		expect(next.refresh).toBe("refresh-2");
	} finally {
		globalThis.fetch = local;
		controller.abort();
	}
});

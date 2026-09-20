"use client";

import { useMutation, useQueryClient } from "@tanstack/react-query";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";

import { Badge, Button, Card, ErrorText } from "@/components/ui";
import { api, errorMessage } from "@/lib/api/client";
import { useAuth } from "@/lib/auth-store";

export default function AcceptInvitePage() {
  const { token } = useParams<{ token: string }>();
  const router = useRouter();
  const queryClient = useQueryClient();
  const email = useAuth((s) => s.user?.email);

  const accept = useMutation({
    mutationFn: async () => {
      const { data, error } = await api.POST("/api/v1/invitations/{token}/accept", {
        params: { path: { token } },
      });
      if (error) throw error;
      return data;
    },
    onSuccess: (data) => {
      void queryClient.invalidateQueries({ queryKey: ["projects"] });
      router.replace(`/p/${data.project_id}`);
    },
  });

  return (
    <div className="mx-auto mt-16 max-w-md">
      <Card className="flex flex-col gap-4 p-6 text-center">
        <p className="text-sm font-medium uppercase tracking-widest text-primary">Invitation</p>
        <h1 className="text-lg font-semibold text-fg">You&apos;ve been invited to a project</h1>
        <p className="text-sm text-fg-secondary">
          Accepting adds you as a member. Invitations are tied to one email address
          {email && (
            <>
              {" "}— you&apos;re signed in as <Badge>{email}</Badge>
            </>
          )}
          .
        </p>
        <Button onClick={() => accept.mutate()} disabled={accept.isPending || accept.isSuccess}>
          {accept.isPending ? "Joining…" : "Accept invitation"}
        </Button>
        <ErrorText>{accept.error ? errorMessage(accept.error) : null}</ErrorText>
        {accept.error && (
          <p className="text-xs text-fg-muted">
            Wrong account? Sign out and back in with the invited address, or ask for a new link.{" "}
            <Link href="/" className="text-accent hover:underline">
              Back to projects
            </Link>
          </p>
        )}
      </Card>
    </div>
  );
}
